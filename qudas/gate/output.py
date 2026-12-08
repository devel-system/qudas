from qudas.core.output_base import QdOutputBase, QdOutputBaseData
from qudas.core.statistics import probability_statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional, Union


@dataclass
class QdGateOutputData(QdOutputBaseData):
    counts: Dict[str, int]
    expectation_value: Optional[float] = None
    shots: Optional[int] = None
    statistics: Optional[Dict[str, Any]] = None


class QdGateOutput(QdOutputBase):
    """量子ゲート方式の計算結果を保持するアウトプットクラス。

    1 ブロックにつき 1 つの結果辞書を保持し、複数ブロック分を
    ``results`` という大域辞書で管理する。

    Notes
    -----
    ``results[block_label]`` で主に読むキー:

    - ``counts`` … 測定ビット列 → 出現回数
    - ``shots`` / ``expectation_value`` / ``device``
    - ``solution`` … 代表解（ある場合）
    - ``statistics`` … 確率統計など（付与される場合）

    ``QdGateExecutor.run`` / ``run_split`` の返り値もこのクラス。

    Examples
    --------
    >>> results = {
    ...     "blockA": {
    ...         "solution": {"x0": 1, "x1": 0},
    ...         "counts": {"00": 100, "11": 200},
    ...         "expectation_value": 0.5,
    ...         "shots": 300,
    ...         "device": "aer_simulator",
    ...     },
    ...     "blockB": {
    ...         "solution": {"x0": 0, "x1": 1},
    ...         "counts": {"00": 150, "11": 150},
    ...         "expectation_value": 0.2,
    ...         "shots": 300,
    ...         "device": "braket_ionq",
    ...     },
    ... }
    >>> qd_out = QdGateOutput(results)
    >>> qd_out.get_block_solution("blockA")
    {'x0': 1, 'x1': 0}
    """

    def __init__(self, results: Optional[Dict[str, QdGateOutputData]] = None):
        self.results = results or {}
        self._attach_statistics()

    def to_dict(self):
        return self.results

    # ------------------------------------------------------------------
    # 統計付与
    # ------------------------------------------------------------------
    def _attach_statistics(self):
        for res in self.results.values():
            counts = res.get("counts")
            if not counts:
                continue

            stats = {
                "probability": probability_statistics(counts),
                "bitstring": {"unique": len(counts)},
            }
            res["statistics"] = stats

    # --------------------------------------------------------------
    # 抽象メソッド実装
    # --------------------------------------------------------------
    def to_sdk_format(self, target: str):  # noqa: D401 – simple method name
        """Backend 依存フォーマットへ変換 (ダミー実装)。"""

        # 本実装では target に応じたフォーマット変換を行う。
        # 未サポートの場合でも呼び出しエラーとならないよう
        # とりあえず内部辞書をそのまま返す。
        return {"target": target, "results": self.results}

    @classmethod
    def from_sdk_format(cls, sdk_obj: Any, target: str) -> "QdGateOutput":
        return cls(sdk_obj["results"])

    def visualize(
        self,
        *,
        show: bool = True,
        save_path: Optional[Union[str, Path]] = None,
    ):  # noqa: D401 – simple method name
        """測定ビット列の Counts と統計情報を可視化する。

        Parameters
        ----------
        show : bool, default=True
            True の場合は ``matplotlib.pyplot.show()`` を呼ぶ。
        save_path : str | Path | None, default=None
            指定時は描画した Figure を保存する（複数ブロック時は末尾 Figure）。

        Returns
        -------
        matplotlib.figure.Figure | list[Figure] | None
            作成した Figure（単一ブロックなら Figure、複数なら list、描画対象なしは None）。
        """

        try:
            import matplotlib.pyplot as plt

            figures: List[Any] = []
            for label, res in self.results.items():
                counts = res.get("counts")
                if not counts:
                    continue

                fig, ax = plt.subplots()
                ax.bar(list(counts.keys()), list(counts.values()))

                stats = res.get("statistics", {}).get("probability")
                title = label
                if stats:
                    title += f" (std={stats['std']:.3f})"
                ax.set_title(title)
                ax.set_xlabel("bitstring")
                ax.set_ylabel("counts")
                figures.append(fig)

            if save_path is not None and figures:
                figures[-1].savefig(save_path, bbox_inches="tight")

            if show and figures:
                plt.show()

            if len(figures) == 1:
                return figures[0]
            return figures if figures else None

        except Exception:
            print("Gate visualize fallback:")
            print(self.results)
            return None


QdGateOut = QdGateOutput
