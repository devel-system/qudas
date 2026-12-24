from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Optional

from qudas.core.base import QdExecutorBase

from .input import QdGateInput
from .output import QdGateOutput


class QdGateExecutor(QdExecutorBase):
    """量子ゲート方式の ``Executor``。

    * デフォルトでは ``qiskit_simulator`` を用いて実行します。
    * :py:meth:`run_split` によりブロック毎に backend を切り替えた並列実行も可能です。
    * 上位の Algorithm 比較では ``backend=`` 付きの Gate Algorithm を優先してください。

    Examples
    --------
    >>> from qudas.gate import QdGateIR, QdGateBlock, QdGateInput, QdGateExecutor  # doctest: +SKIP
    >>> block = QdGateBlock(  # doctest: +SKIP
    ...     [QdGateIR("h", targets=[0]), QdGateIR("measure", targets=[0], clbits=[0])],
    ...     label="block0",
    ... )
    >>> out = QdGateExecutor(provider="qiskit").run(QdGateInput([block]))  # doctest: +SKIP
    >>> sorted(out.results["block0"]["counts"]), out.results["block0"]["shots"]  # doctest: +SKIP
    (['0', '1'], 1024)
    """

    # --------------------------------------------------------------
    # コンストラクタ / 共通パラメータ
    # --------------------------------------------------------------
    def __init__(
        self,
        provider: str = "default",
        provider_config: Optional[Dict[str, Any]] = None,
        provider_map: Optional[Dict[str, str]] = None,
        provider_config_map: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """Parameters
        ----------
        provider : str, optional
            The provider to use for the executor. (e.g. "qiskit", "braket")
        provider_config : dict[str, Any], optional
            The configuration for the provider.
        provider_map : dict[str, str], optional
            The mapping of block labels to providers. (e.g. {"block0": "qiskit", "block1": "braket"})
        provider_config_map : dict[str, dict[str, Any]], optional
            The mapping of block labels to provider configurations. (e.g. {"block0": {"backend": "qiskit_simulator"}, "block1": {"backend": "braket_ionq"}})
        """
        super().__init__(provider, provider_config, provider_map, provider_config_map)

    # --------------------------------------------------------------
    # パブリック API
    # --------------------------------------------------------------
    def run(
        self, input_data: QdGateInput
    ) -> QdGateOutput:  # noqa: D401 – simple method name
        """単一の :class:`QdGateInput` を実行し、``QdGateOutput`` を返す。

        Parameters
        ----------
        input_data : QdGateInput
            実行対象の量子回路ブロックを含む入力。

        Returns
        -------
        QdGateOutput
            ブロック名をキーにした実行結果を ``results`` に保持する。
            各ブロック辞書で主に読むキーは ``counts`` / ``shots`` / ``solution``
            （詳細は ``QdGateOutput``）。
        """
        block = input_data.block
        provider = self.resolve_provider(block.label)
        config = self.resolve_provider_config(block.label)
        _, result = self._run_single_block(block, provider, config)
        return QdGateOutput({block.label: result})

    def run_split(
        self, input_data: QdGateInput
    ) -> QdGateOutput:  # noqa: D401 – simple method name
        """入力をブロックごとに分割して並列実行します。

        Parameters
        ----------
        input_data : QdGateInput
            実行対象の量子回路ブロックを含む入力。

        Returns
        -------
        QdGateOutput
            ブロック名をキーにした実行結果を ``results`` に保持する
            （``run`` と同じ契約。各ブロックは ``counts`` / ``shots`` など）。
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
                label, result = future.result()
                results[label] = result

        return QdGateOutput(results)

    # --------------------------------------------------------------
    # 内部ユーティリティ
    # --------------------------------------------------------------
    def _run_single_block(self, block, provider: str, kwargs: Dict[str, Any]):
        """1 ブロック分の量子回路を指定バックエンドで実行。"""
        # --- 現在は QuantumCircuitBlock (SDK 非依存) をサポート ------------------
        if provider == "qiskit" or provider == "default":
            # ``block`` の型に応じて回路を用意
            if hasattr(block, "gates"):
                # 新しい QuantumCircuitBlock 形式
                circuit = self._block_to_qiskit(block)
            else:
                # 旧形式: ``circuit`` 属性に直接 qiskit.QuantumCircuit が入っている想定
                circuit = self._ensure_qiskit_circuit(getattr(block, "circuit", None))

            result = self._run_qiskit(circuit, **kwargs)
        elif provider == "pennylane":
            result = self._run_pennylane(block, **kwargs)
        else:
            raise NotImplementedError(f"Provider '{provider}' は未サポートです。")

        return block.label, result

    # ------------------------------------------------------------------
    # 量子回路ブロック → Qiskit 変換
    # ------------------------------------------------------------------
    @staticmethod
    def _block_to_qiskit(block):
        """QuantumCircuitBlock を Qiskit ``QuantumCircuit`` へ変換する。"""

        try:
            from qiskit import QuantumCircuit  # type: ignore
        except ImportError:
            return QdGateExecutor._ir_to_qiskit(None)

        has_measure = any(
            g.gate.lower() == "measure" for g in block.gates
        )
        max_clbit = max(
            (
                max(g.clbits)
                for g in block.gates
                if getattr(g, "clbits", None)
            ),
            default=-1,
        )
        if has_measure:
            num_clbits = max(block.num_qubits, max_clbit + 1)
            qc = QuantumCircuit(block.num_qubits, num_clbits)
        else:
            qc = QuantumCircuit(block.num_qubits)

        for gate_ir in block.gates:
            gate_name = gate_ir.gate.lower()
            qargs = gate_ir.controls + gate_ir.targets

            if gate_name == "measure":
                clbits = getattr(gate_ir, "clbits", None)
                if clbits:
                    for q_idx, c_idx in zip(qargs, clbits):
                        qc.measure(q_idx, c_idx)
                else:
                    for q_idx in qargs:
                        qc.measure(q_idx, q_idx)
                continue

            if not hasattr(qc, gate_name):
                raise ValueError(f"Unsupported gate in QdGateExecutor: {gate_ir.gate!r}")

            method = getattr(qc, gate_name)
            if gate_ir.params:
                method(*gate_ir.params, *qargs)
            else:
                method(*qargs)

        if not has_measure:
            qc.measure_all()

        return qc

    # ------------------------------------------------------------------
    # backend 実装
    # ------------------------------------------------------------------
    @staticmethod
    def _run_qiskit(circuit, **kwargs):
        """Qiskit Aer を用いて回路をシミュレーション。"""

        try:
            from qiskit_aer import AerSimulator  # type: ignore

            run_kwargs = {k: v for k, v in kwargs.items() if k != "backend"}
            shots = int(run_kwargs.pop("shots", 1024))
            backend = AerSimulator()
            result = backend.run(circuit, shots=shots, **run_kwargs).result()
            counts = result.get_counts()
            return {
                "counts": dict(counts),
                "shots": shots,
                "bit_order": "little_endian",
                "device": "qiskit_simulator",
            }

        except Exception:  # noqa: BLE001 – ImportError or runtime errors
            # qiskit 非インストール or その他エラー → naive fallback
            return QdGateExecutor._run_naive(device="qiskit_simulator(fallback)")

    @staticmethod
    def _run_pennylane(block, **kwargs):
        """PennyLane (`default.qubit`) を用いてブロックを実行し共通スキーマへ正規化。"""
        from qudas.exchange.pennylane_io import run_ir_counts_pennylane
        from qudas.gate.ir import QdAlgorithmIR

        if hasattr(block, "gates"):
            ir = QdAlgorithmIR(
                gates=list(block.gates),
                num_qubits=getattr(block, "num_qubits", None),
            )
        elif getattr(block, "circuit", None) is not None:
            ir = QdAlgorithmIR.from_qasm(block.circuit)
        else:
            raise ValueError("PennyLane provider requires QdGateBlock with 'gates' or convertible 'circuit'")

        shots = int(kwargs.get("shots", 1024))
        seed = kwargs.get("seed", kwargs.get("seed_simulator", None))
        counts = run_ir_counts_pennylane(ir, shots=shots, seed=seed)
        return {
            "counts": dict(counts),
            "shots": shots,
            "bit_order": "little_endian",
            "device": "pennylane_default_qubit",
        }

    # ------------------------------------------------------------------
    # フォールバック実装
    # ------------------------------------------------------------------
    @staticmethod
    def _run_naive(device: str = "naive"):
        """依存ライブラリが無い環境向けの簡易実装。"""
        warnings.warn(
            f"QdGateExecutor falling back to naive result (device={device!r}). "
            "This path will require an explicit opt-in in a future release.",
            UserWarning,
            stacklevel=2,
        )
        # とりあえず半々のビット列が得られたと仮定
        return {
            "counts": {"00": 512, "11": 512},
            "shots": 1024,
            "bit_order": "little_endian",
            "device": device,
        }

    # ------------------------------------------------------------------
    # 変換ユーティリティ
    # ------------------------------------------------------------------
    @staticmethod
    def _ir_to_qiskit(ir):
        """`QuAlgorithmIR` → Qiskit ``QuantumCircuit`` 変換。

        現状は最小実装として、ゲート情報を無視し 1qubit の Hadamard + 測定を生成。
        IR がよりリッチになった際はここで map してください。
        """
        try:
            from qiskit import QuantumCircuit  # type: ignore

            qc = QuantumCircuit(1, 1)
            qc.h(0)
            qc.measure(0, 0)
            return qc
        except Exception:
            # qiskit 無い場合はダミーを返す (呼び出し側でフォールバック)
            return None

    @staticmethod
    def _ensure_qiskit_circuit(obj):
        """入力が QuantumCircuit でない場合はダミー回路へ置き換える。"""
        try:
            from qiskit import QuantumCircuit  # type: ignore

            if isinstance(obj, QuantumCircuit):
                return obj
        except Exception:
            pass  # qiskit import error → fallthrough

        # fallback dummy circuit
        return QdGateExecutor._ir_to_qiskit(None)


# 下位互換性維持のためのエイリアス -----------------------------------------
QdGateExec = QdGateExecutor
