from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Tuple, Optional, List

from qudas.core.base import QdExecutorBase
from qudas.core.statistics import energy_statistics

from .input import QdAnnealingInput
from .output import QdAnnealingOutput


class QdAnnealingExecutor(QdExecutorBase):
    """複数デバイスへの並列実行をサポートするアニーリング用 Executor。

    変換だけの場合は :class:`~qudas.annealing.QdAnnealingIR` /
    :class:`~qudas.qudata.QuData` を使い、比較実験は Algorithm 層を優先する。

    Examples
    --------
    >>> from qudas.annealing import (  # doctest: +SKIP
    ...     QdAnnealingIR,
    ...     QdAnnealingBlock,
    ...     QdAnnealingInput,
    ...     QdAnnealingExecutor,
    ... )
    >>> ir = QdAnnealingIR({("q0", "q0"): 1.0, ("q0", "q1"): -1.0})  # doctest: +SKIP
    >>> out = QdAnnealingExecutor(provider="dimod").run(  # doctest: +SKIP
    ...     QdAnnealingInput(blocks=[QdAnnealingBlock(ir, label="block0")])
    ... )
    >>> out.get_block_solution("block0"), out.results["block0"]["energy"]  # doctest: +SKIP
    ({'q0': 0, 'q1': 0}, 0.0)
    """

    # --------------------------------------------------------------
    # コンストラクタ / パラメータ
    # --------------------------------------------------------------
    def __init__(
        self,
        provider: str = "default",
        provider_config: Optional[Dict[str, Any]] = None,
        provider_map: Optional[Dict[str, str]] = None,
        provider_config_map: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        """Parameters
        ----------
        provider : str, optional
            The provider to use for the executor. (e.g. "amplify", "dimod")
        provider_config : dict[str, Any], optional
            The configuration for the provider.
        provider_map : dict[str, str], optional
            The mapping of block labels to providers. (e.g. {"block0": "amplify", "block1": "dimod"})
        provider_config_map : dict[str, dict[str, Any]], optional
            The mapping of block labels to provider configurations. (e.g. {"block0": {"backend": "amplify"}, "block1": {"backend": "dimod"}})
        """
        super().__init__(provider, provider_config, provider_map, provider_config_map)

    # --------------------------------------------------------------
    # パブリック API
    # --------------------------------------------------------------
    def run(
        self, input_data: QdAnnealingInput
    ) -> QdAnnealingOutput:  # noqa: D401 – simple method name
        """単一の :class:`QdAnnealingInput` を実行し、 ``QdAnnealingOutput`` を返却。

        Parameters
        ----------
        input_data : QdAnnealingInput
            実行対象の量子アニーリングブロックを含む入力。

        Returns
        -------
        QdAnnealingOutput
            ブロック名をキーにした実行結果を ``results`` に保持する。
            各ブロック辞書で主に読むキーは ``solution`` / ``energy`` / ``device``
            （詳細は ``QdAnnealingOutput``）。
        """
        block = input_data.block
        provider = self.resolve_provider(block.label)
        config = self.resolve_provider_config(block.label)

        _, raw = self._run_single_block(block, provider, config)
        target = "dimod" if provider in ("neal", "simulated_annealing") else provider
        out = QdAnnealingOutput.from_sdk_format(raw, target=target)
        if provider in ("neal", "simulated_annealing") and "block0" in out.results:
            out.results["block0"]["device"] = "neal"
        if block.label != "block0" and "block0" in out.results:
            out.results[block.label] = out.results.pop("block0")

        return out

    def run_split(
        self, input_data: QdAnnealingInput
    ) -> QdAnnealingOutput:  # noqa: D401 – simple method name
        """与えられた複数ブロックを並列実行し、結果を ``QdAnnealingOutput`` で返す。

        Parameters
        ----------
        input_data : QdAnnealingInput
            実行対象の量子アニーリングブロックを含む入力。

        Returns
        -------
        QdAnnealingOutput
            ブロック名をキーにした実行結果を ``results`` に保持する
            （``run`` と同じ契約。各ブロックは ``solution`` / ``energy`` など）。
        """

        if not hasattr(input_data, "blocks"):
            raise AttributeError("input_data は 'blocks' 属性を持つ必要があります。")

        results: Dict[str, Dict[str, Any]] = {}

        # 並列実行 (CPU バウンドではないため ThreadPoolExecutor で十分)
        with ThreadPoolExecutor() as pool:
            future_map = {
                pool.submit(
                    self._run_single_block,
                    block,
                    self.resolve_provider(block.label),
                    self.resolve_provider_config(block.label),
                ): block.label
                for block in input_data.blocks
            }

            for future in as_completed(future_map):
                label = future_map[future]
                _, raw = future.result()
                provider = self.resolve_provider(label)
                target = (
                    "dimod" if provider in ("neal", "simulated_annealing") else provider
                )

                out = QdAnnealingOutput.from_sdk_format(raw, target=target)
                if (
                    provider in ("neal", "simulated_annealing")
                    and "block0" in out.results
                ):
                    out.results["block0"]["device"] = "neal"
                # label に揃える
                if label != "block0" and "block0" in out.results:
                    out.results[label] = out.results.pop("block0")

                results.update(out.results)

        return QdAnnealingOutput(results)

    # --------------------------------------------------------------
    # 内部ユーティリティ
    # --------------------------------------------------------------
    def _run_single_block(self, block, provider: str, kwargs: Dict[str, Any]):
        """1 ブロック分の QUBO を指定バックエンドで解く。"""
        offset = float(getattr(block.qubo, "offset", 0.0))

        if provider == "amplify":
            raw = self._run_amplify(block.qubo, offset=offset, **kwargs)
        elif provider in ("dimod", "default"):
            raw = self._run_dimod(block.qubo, offset=offset, **kwargs)
        elif provider in ("neal", "simulated_annealing"):
            raw = self._run_neal(block.qubo, offset=offset, **kwargs)
        else:
            raise NotImplementedError(f"Provider '{provider}' は未サポートです。")

        return block.label, raw

    # ------------------------------------------------------------------
    # backend 実装
    # ------------------------------------------------------------------
    @staticmethod
    def _run_neal(qubo: Dict[Tuple[str, str], float], **kwargs):
        """dwave-neal (SimulatedAnnealingSampler) を用いて QUBO を解く。"""
        import dimod  # type: ignore
        import neal  # type: ignore

        linear: Dict[Any, float] = {}
        quadratic: Dict[Tuple[Any, Any], float] = {}
        for (i, j), coeff in qubo.items():
            if i == j:
                linear[i] = linear.get(i, 0.0) + float(coeff)
            else:
                quadratic[(i, j)] = quadratic.get((i, j), 0.0) + float(coeff)

        offset = float(kwargs.get("offset", getattr(qubo, "offset", 0.0)))
        bqm = dimod.BinaryQuadraticModel(linear, quadratic, offset, vartype="BINARY")
        sample_kwargs: Dict[str, Any] = {
            "num_reads": int(kwargs.get("num_reads", 100)),
            "num_sweeps": int(kwargs.get("num_sweeps", 1000)),
        }
        if kwargs.get("beta_range") is not None:
            sample_kwargs["beta_range"] = tuple(float(x) for x in kwargs["beta_range"])
        if kwargs.get("seed") is not None:
            sample_kwargs["seed"] = int(kwargs["seed"])
        sampler = neal.SimulatedAnnealingSampler()
        return sampler.sample(bqm, **sample_kwargs)

    @staticmethod
    def _run_amplify(qubo: Dict[Tuple[str, str], float], **kwargs):
        """Fixstars Amplify を用いて QUBO を解く。(トークン未設定時はフォールバック)"""

        try:
            from amplify import VariableGenerator, Model, FixstarsClient, solve  # type: ignore

            # QUBO dict -> Amplify Poly へ変換
            gen = VariableGenerator()
            variables = {}
            for key in qubo.keys():
                for var_name in key:
                    if var_name not in variables:
                        variables[var_name] = gen.scalar("Binary", name=str(var_name))

            poly = 0
            for key, coeff in qubo.items():
                term = 1
                for var_name in key:
                    term *= variables[var_name]
                poly += coeff * term
            offset = float(kwargs.get("offset", getattr(qubo, "offset", 0.0)))
            if offset != 0.0:
                poly = poly + offset

            model = Model(poly)

            client = FixstarsClient()
            token = os.getenv("AMPLIFY_TOKEN")
            if token:
                client.token = token

            return solve(model, client)

        except Exception:  # noqa: BLE001 – Any failure → フォールバック
            # Amplify が使えない場合は naive 解法にフォールバック
            return QdAnnealingExecutor._run_naive_with_stats(
                qubo, device="amplify(fallback)"
            )

    @staticmethod
    def _run_dimod(qubo: Dict[Tuple[str, str], float], **kwargs):
        """Dimod の ExactSolver で QUBO を解く。dimod が無い場合はフォールバック。"""

        try:
            import dimod  # type: ignore

            linear = {}
            quadratic = {}
            for (i, j), coeff in qubo.items():
                if i == j:
                    linear[i] = linear.get(i, 0.0) + coeff
                else:
                    quadratic[(i, j)] = quadratic.get((i, j), 0.0) + coeff

            offset = float(kwargs.get("offset", getattr(qubo, "offset", 0.0)))
            bqm = dimod.BinaryQuadraticModel(
                linear, quadratic, offset, vartype="BINARY"
            )
            sampler = dimod.ExactSolver()
            return sampler.sample(bqm)

        except Exception:  # noqa: BLE001 – ImportError or others
            return QdAnnealingExecutor._run_naive_with_stats(
                qubo,
                device="dimod(fallback)",
                offset=float(kwargs.get("offset", getattr(qubo, "offset", 0.0))),
            )

    # ------------------------------------------------------------------
    # フォールバック: 単純評価 (すべて 0 に固定)
    # ------------------------------------------------------------------
    @staticmethod
    def _run_naive_with_stats(
        qubo: Dict[Tuple[str, str], float],
        device="naive",
        energies: Optional[List[float]] = None,
        **kwargs,
    ):
        warnings.warn(
            f"QdAnnealingExecutor falling back to naive result (device={device!r}). "
            "This path will require an explicit opt-in in a future release.",
            UserWarning,
            stacklevel=2,
        )
        vars_set = set()
        for key in qubo.keys():
            vars_set.update(key)
        solution = {v: 0 for v in vars_set}
        energy = float(kwargs.get("offset", getattr(qubo, "offset", 0.0)))
        energies_list = energies if energies is not None else [energy]

        stats = {
            "energy": energy_statistics(energies_list),
            "bitstring": {"unique": 1},
        }

        return {
            "solution": solution,
            "energy": energy,
            "energies": energies_list,
            "statistics": stats,
            "device": device,
        }


# エイリアス
QdAnnExec = QdAnnealingExecutor
