from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:  # pragma: no cover
    import dimod
    import networkx as nx
    import numpy as np
    import pandas as pd
    import sympy
    from amplify import Poly
    from pulp import LpProblem
    from pyqubo import Base


class QdAnnealingIR(Mapping):
    """量子アニーリング用の中間表現 (QUBO) を表すクラス。

    旧 `QuDataInput` で担っていた QUBO 変換・演算機能を移植した。
    `qubo` は dict で保持し、キーは変数名のタプル、値は係数。
    Public facade は :class:`~qudas.qudata.QuData` も利用できる。

    QUBO 規約::

        E(x) = sum_{(i, j) in qubo} Q_{(i,j)} x_i x_j + offset,  x_i in {0, 1}
        - 対角項 (i, i) は x_i^2 = x_i より線形項 Q_{(i,i)} x_i として扱う。
        - 非対角項で (i, j) と (j, i) (i != j) が両方存在する場合は、
          x^T Q x の定義に従い係数の和 (Q_{(i,j)} + Q_{(j,i)}) x_i x_j として扱う。

    Examples
    --------
    >>> import numpy as np
    >>> from qudas.annealing import QdAnnealingIR
    >>> ir = QdAnnealingIR({("q0", "q0"): 1.0, ("q0", "q1"): -1.0})
    >>> ir.offset
    0.0
    >>> QdAnnealingIR().from_array(np.eye(2)).to_array().shape
    (2, 2)
    """

    # ------------------------------
    # コンストラクタ & 演算子オーバーロード
    # ------------------------------
    def __init__(self, qubo: Optional[dict] = None, *, offset: float = 0.0):
        self.qubo: dict = {}
        self.offset: float = float(offset)
        if qubo is None:
            self.qubo = {}
        elif isinstance(qubo, dict):
            self.qubo = qubo
        else:
            raise TypeError(f"{type(qubo)}は対応していない型です。")

    # 辞書の比較でキー順を無視する際に使うユーティリティ
    @staticmethod
    def _merge_dict(a: dict, b: dict, op):
        """2つの QUBO dict を merge し、値は op で結合"""
        result = a.copy()
        for k, v in b.items():
            if k in result:
                result[k] = op(result[k], v)
            else:
                result[k] = op(0, v)
        return result

    def __add__(self, other: "QdAnnealingIR") -> "QdAnnealingIR":
        return QdAnnealingIR(
            self._merge_dict(self.qubo, other.qubo, lambda x, y: x + y),
            offset=self.offset + getattr(other, "offset", 0.0),
        )

    def __sub__(self, other: "QdAnnealingIR") -> "QdAnnealingIR":
        return QdAnnealingIR(
            self._merge_dict(self.qubo, other.qubo, lambda x, y: x - y),
            offset=self.offset - getattr(other, "offset", 0.0),
        )

    def __mul__(self, other: "QdAnnealingIR") -> "QdAnnealingIR":
        qubo = {}
        for k1, v1 in self.qubo.items():
            for k2, v2 in other.qubo.items():
                key_set = set(k1 + k2)
                # 既に存在するkeyがあるか確認
                found = False
                for _k in qubo.keys():
                    if key_set == set(_k):
                        qubo[_k] += v1 * v2
                        found = True
                        break
                if not found:
                    if len(key_set) == 1:
                        var = next(iter(key_set))
                        qubo[(var, var)] = v1 * v2
                    else:
                        qubo[tuple(sorted(key_set, key=str))] = v1 * v2

        c1 = float(self.offset)
        c2 = float(getattr(other, "offset", 0.0))
        if c2 != 0.0:
            for k1, v1 in self.qubo.items():
                qubo[k1] = qubo.get(k1, 0.0) + c2 * v1
        if c1 != 0.0:
            for k2, v2 in other.qubo.items():
                qubo[k2] = qubo.get(k2, 0.0) + c1 * v2
        return QdAnnealingIR(qubo, offset=c1 * c2)

    def __pow__(self, other: int) -> "QdAnnealingIR":
        if isinstance(other, bool) or not isinstance(other, int):
            raise TypeError(f"{type(other)}は対応していない型です。")
        if other < 0:
            raise ValueError(f"負のべき乗はサポートされていません: {other}")
        if other == 0:
            return QdAnnealingIR({}, offset=1.0)
        result = QdAnnealingIR(dict(self.qubo), offset=self.offset)
        for _ in range(1, other):
            result = result * self
        return result

    # ------------------------------
    # 変換 (from_*)
    # ------------------------------
    def from_pulp(self, prob: "LpProblem") -> "QdAnnealingIR":  # type: ignore[name-defined]
        from pulp import LpProblem  # local import to avoid heavy dep if未使用

        if isinstance(prob, LpProblem):
            qubo = {}
            for var in prob.objective.to_dict():
                qubo[(var["name"], var["name"])] = var["value"]
            self.qubo = qubo
            self.offset = float(getattr(prob.objective, "constant", 0.0) or 0.0)
            return self
        raise TypeError(f"{type(prob)}は対応していない型です。")

    def from_amplify(self, prob: "Poly") -> "QdAnnealingIR":  # type: ignore[name-defined]
        from amplify import Poly  # type: ignore

        if isinstance(prob, Poly):
            variables = prob.variables
            qubo: dict = {}
            offset = 0.0
            for key, value in prob.as_dict().items():
                if len(key) == 0:
                    offset += float(value)
                elif len(key) == 1:
                    vname = variables[key[0]].name
                    qubo[(vname, vname)] = qubo.get((vname, vname), 0.0) + value
                elif len(key) == 2:
                    k_pair = (variables[key[0]].name, variables[key[1]].name)
                    qubo[k_pair] = qubo.get(k_pair, 0.0) + value
                else:
                    raise ValueError("3変数以上は対応していません。")
            self.qubo = qubo
            self.offset = offset
            return self
        raise TypeError(f"{type(prob)}は対応していない型です。")

    def from_pyqubo(self, prob: "Base") -> "QdAnnealingIR":  # type: ignore[name-defined]
        from pyqubo import Base  # type: ignore

        if isinstance(prob, Base):
            qubo_tuple = prob.compile().to_qubo()
            self.qubo = qubo_tuple[0]
            self.offset = float(qubo_tuple[1]) if len(qubo_tuple) > 1 else 0.0
            return self
        raise TypeError(f"{type(prob)}は対応していない型です。")

    def from_array(self, prob: "np.ndarray") -> "QdAnnealingIR":  # type: ignore[name-defined]
        import numpy as np  # noqa

        if isinstance(prob, np.ndarray):
            if prob.ndim != 2 or prob.shape[0] != prob.shape[1]:
                raise ValueError(
                    f"QUBO行列は2次元正方配列である必要があります: shape={prob.shape}"
                )
            qubo: dict = {}
            for i, ai in enumerate(prob):
                for j, aij in enumerate(ai):
                    if aij == 0:
                        continue
                    if (f"q_{j}", f"q_{i}") in qubo:
                        qubo[(f"q_{j}", f"q_{i}")] += aij
                    else:
                        qubo[(f"q_{i}", f"q_{j}")] = aij
            self.qubo = qubo
            self.offset = 0.0
            return self
        raise TypeError(f"{type(prob)}は対応していない型です。")

    def from_csv(self, path: str, encoding: str = "utf-8-sig") -> "QdAnnealingIR":
        import csv  # local import

        try:
            with open(path, encoding=encoding, newline="") as f:
                qubo: dict = {}
                csvreader = csv.reader(f)
                for i, ai in enumerate(csvreader):
                    for j, aij in enumerate(ai):
                        if float(aij) == 0:
                            continue
                        if (f"q_{j}", f"q_{i}") in qubo:
                            qubo[(f"q_{j}", f"q_{i}")] += float(aij)
                        else:
                            qubo[(f"q_{i}", f"q_{j}")] = float(aij)
                self.qubo = qubo
                self.offset = 0.0
                return self
        except Exception as e:
            raise ValueError("読み取りエラー") from e

    def from_json(self, path: str) -> "QdAnnealingIR":
        import json  # local import

        try:
            with open(path) as f:
                qubo: dict = {}
                jd = json.load(f)
                for q in jd["qubo"]:
                    qubo[(q["key"][0], q["key"][1])] = q["value"]
                self.qubo = qubo
                self.offset = float(jd.get("offset", 0.0))
                return self
        except Exception as e:
            raise ValueError("読み取りエラー") from e

    def from_networkx(self, prob: "nx.Graph") -> "QdAnnealingIR":  # type: ignore[name-defined]
        import networkx as nx  # noqa

        if isinstance(prob, nx.Graph):
            qubo: dict = {}
            for e in prob.edges():
                if (f"q_{e[0]}", f"q_{e[1]}") in qubo:
                    qubo[(f"q_{e[0]}", f"q_{e[1]}")] += 1
                else:
                    qubo[(f"q_{e[0]}", f"q_{e[1]}")] = 1
            self.qubo = qubo
            self.offset = 0.0
            return self
        raise TypeError(f"{type(prob)}は対応していない型です。")

    def from_pandas(self, prob: "pd.DataFrame") -> "QdAnnealingIR":  # type: ignore[name-defined]
        import pandas as pd  # noqa

        if isinstance(prob, pd.DataFrame):
            key1_list = prob.columns.tolist()
            key2_list = prob.index.tolist()
            qubo: dict = {}
            for k1 in key1_list:
                for k2 in key2_list:
                    val = prob.loc[k2, k1]
                    if val == 0:
                        continue
                    if (k2, k1) in qubo:
                        qubo[(k2, k1)] += val
                    else:
                        qubo[(k1, k2)] = val
            self.qubo = qubo
            self.offset = 0.0
            return self
        raise TypeError(f"{type(prob)}は対応していない型です。")

    def from_dimod_bqm(self, prob: "dimod.BinaryQuadraticModel") -> "QdAnnealingIR":  # type: ignore[name-defined]
        import dimod  # noqa

        if isinstance(prob, dimod.BinaryQuadraticModel):
            if getattr(prob, "vartype", None) != dimod.BINARY:
                prob = prob.change_vartype("BINARY", inplace=False)
            qubo = {}
            for (u, v), val in prob.quadratic.items():
                key = (u, v) if str(u) <= str(v) else (v, u)
                qubo[key] = qubo.get(key, 0.0) + val
            for k, v in prob.linear.items():
                if v == 0:
                    continue
                qubo[(k, k)] = qubo.get((k, k), 0.0) + v
            self.qubo = qubo
            self.offset = float(getattr(prob, "offset", 0.0))
            return self
        raise TypeError(f"{type(prob)}は対応していない型です。")

    def from_sympy(self, prob: "sympy.core.expr.Expr") -> "QdAnnealingIR":  # type: ignore[name-defined]
        import sympy  # noqa

        if isinstance(prob, sympy.core.expr.Expr):
            expanded = sympy.expand(prob)
            coeffs = expanded.as_coefficients_dict()
            qubo: dict = {}
            offset = 0.0
            for monom, coeff in coeffs.items():
                val = (
                    int(coeff) if getattr(coeff, "is_Integer", False) else float(coeff)
                )
                if monom == 1:
                    offset += float(val)
                    continue
                powers = monom.as_powers_dict()
                vars_in_term = sorted(
                    (str(sym) for sym, exp in powers.items() if exp >= 1),
                    key=str,
                )
                if len(vars_in_term) == 0:
                    offset += float(val)
                elif len(vars_in_term) == 1:
                    v = vars_in_term[0]
                    qubo[(v, v)] = qubo.get((v, v), 0) + val
                elif len(vars_in_term) == 2:
                    a, b = vars_in_term
                    qubo[(a, b)] = qubo.get((a, b), 0) + val
                else:
                    raise ValueError("3変数以上は対応していません。")
            self.qubo = qubo
            self.offset = float(offset)
            return self
        raise TypeError(f"{type(prob)}は対応していない型です。")

    # ------------------------------
    # 変換 (to_*)
    # ------------------------------
    def to_pulp(self):
        from pulp import LpVariable, LpProblem, LpMinimize  # local import

        variables = sorted(set(k for key in self.qubo.keys() for k in key), key=str)
        qubo_prob = LpProblem('QUBO', LpMinimize)
        if hasattr(qubo_prob, "add_variable"):
            q = [
                qubo_prob.add_variable(str(name), lowBound=0, upBound=1, cat='Binary')
                for name in variables
            ]
        else:
            q = [
                LpVariable(str(name), lowBound=0, upBound=1, cat='Binary')
                for name in variables
            ]
        _qubo = 0
        for key, value in self.qubo.items():
            if key[0] == key[1]:
                variable_index = variables.index(key[0])
                _qubo += q[variable_index] * value
            else:
                raise ValueError("pulpは2変数以上に対応していません。")
        if self.offset != 0.0:
            _qubo += float(self.offset)
        qubo_prob += _qubo
        return qubo_prob

    def to_amplify(self):
        from amplify import Poly, VariableGenerator  # type: ignore

        variables = sorted(set(k for key in self.qubo.keys() for k in key), key=str)

        if not variables:
            return Poly(float(self.offset))

        gen = VariableGenerator()
        labeled_q = {
            str(name): gen.scalar("Binary", name=str(name)) for name in variables
        }

        qubo_poly = 0
        for key, value in self.qubo.items():
            sub_qubo = 1
            for k in key:
                sub_qubo *= labeled_q[str(k)]
            qubo_poly += sub_qubo * value
        if self.offset != 0.0:
            qubo_poly = qubo_poly + float(self.offset)
        return qubo_poly

    def to_pyqubo(self):
        from pyqubo import Binary, Num  # type: ignore

        variables = sorted(set(k for key in self.qubo.keys() for k in key), key=str)
        if not variables:
            return Num(float(self.offset))
        q = [Binary(str(variable)) for variable in variables]
        qubo_expr = 0
        for key, value in self.qubo.items():
            sub_qubo = 1
            for k in key:
                variable_index = variables.index(k)
                sub_qubo *= q[variable_index]
            qubo_expr += sub_qubo * value
        if self.offset != 0.0:
            qubo_expr = qubo_expr + float(self.offset)
        return qubo_expr

    def to_array(self):
        import numpy as np  # noqa

        variables = sorted(list(set(k for key in self.qubo.keys() for k in key)))
        qubo_arr = np.zeros((len(variables), len(variables)))
        for key, value in self.qubo.items():
            if len(key) == 2:
                variable_index_0 = variables.index(key[0])
                variable_index_1 = variables.index(key[1])
                qubo_arr[variable_index_0, variable_index_1] += value
            else:
                raise ValueError("matrixは3変数以上に対応していません。")
        return qubo_arr

    def to_csv(self, name: str = "qudata") -> None:
        import csv  # noqa

        qubo_arr = self.to_array()
        try:
            with open(f"{name}.csv", 'w') as f:
                writer = csv.writer(f)
                writer.writerows(qubo_arr)
        except Exception as e:
            raise ValueError("書き出しエラー") from e

    def to_json(self, name: str = "qudata") -> None:
        import json  # noqa

        qubo_json = [
            {"key": list(key), "value": value} for key, value in self.qubo.items()
        ]
        try:
            with open(f"{name}.json", 'w') as f:
                json.dump({"qubo": qubo_json, "offset": self.offset}, f, indent=4)
        except Exception as e:
            raise ValueError("書き出しエラー") from e

    def to_networkx(self):
        import networkx as nx  # noqa

        variables = sorted(set(k for key in self.qubo.keys() for k in key), key=str)
        G = nx.Graph()
        G.add_nodes_from(variables)
        for key, value in self.qubo.items():
            if len(key) == 2 and key[0] != key[1]:
                u, v = key[0], key[1]
                if G.has_edge(u, v):
                    G[u][v]["weight"] = float(G[u][v].get("weight", 0.0)) + float(value)
                else:
                    G.add_edge(u, v, weight=float(value))
        return G

    def to_pandas(self):
        import pandas as pd  # noqa

        variables = sorted(set(k for key in self.qubo.keys() for k in key))
        df = pd.DataFrame(0.0, index=variables, columns=variables)
        for key, value in self.qubo.items():
            df.loc[key[0], key[1]] += value
        return df

    def to_dimod_bqm(self):
        import dimod  # noqa

        linear = {}
        quadratic = {}
        for key, value in self.qubo.items():
            if key[0] == key[1]:
                linear[key[0]] = linear.get(key[0], 0.0) + value
            else:
                pair = (key[0], key[1])
                quadratic[pair] = quadratic.get(pair, 0.0) + value
        return dimod.BinaryQuadraticModel(
            linear, quadratic, self.offset, vartype='BINARY'
        )

    def to_sympy(self):
        import sympy  # noqa

        expr = sympy.Integer(0)
        for (i, j), value in self.qubo.items():
            if i == j:
                # 対角項（一次項として扱う）
                expr += sympy.Symbol(str(i)) * value
            else:
                # 非対角項（二次項）
                expr += sympy.Symbol(str(i)) * sympy.Symbol(str(j)) * value
        if self.offset != 0.0:
            expr += (
                sympy.Float(self.offset)
                if not float(self.offset).is_integer()
                else sympy.Integer(int(self.offset))
            )
        return expr

    def canonicalize(self, *, atol: float = 0.0) -> "QdAnnealingIR":
        """対称非対角項 (i,j)+(j,i) を上三角へ正規化し、ゼロ係数を除いた新 IR を返す。"""
        merged: dict = {}
        for key, value in self.qubo.items():
            if len(key) == 2:
                i, j = key
                if i == j:
                    ckey = (i, i)
                else:
                    ckey = (i, j) if str(i) <= str(j) else (j, i)
            else:
                ckey = tuple(sorted(key, key=str))
            merged[ckey] = merged.get(ckey, 0.0) + float(value)
        if atol > 0.0:
            merged = {k: v for k, v in merged.items() if abs(v) > atol}
        return QdAnnealingIR(qubo=merged, offset=self.offset)

    def evaluate(self, assignment: dict) -> float:
        """任意の 0/1 変数割当に対して E(x) = sum Q_k prod_{v in k} x_v + offset を計算する。"""
        energy = float(self.offset)
        for key, coeff in self.qubo.items():
            prod = 1
            for var in key:
                val = assignment.get(var, assignment.get(str(var), 0))
                prod *= int(val)
            energy += float(coeff) * prod
        return float(energy)

    # ------------------------------
    # ユーティリティ
    # ------------------------------
    def to_dict(self) -> dict:
        """簡易ダンプ"""
        return self.qubo

    # alias for old name
    @classmethod
    def from_dict(cls, data: dict) -> "QdAnnealingIR":
        return cls(qubo=data)

    # 旧 API との互換性: qubo プロパティを prob にも提供
    @property
    def prob(self):
        return self.qubo

    # 比較用
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QdAnnealingIR):
            return False
        return self.qubo == other.qubo and abs(self.offset - other.offset) <= 1e-12

    # Mapping インターフェース
    def __len__(self):
        return len(self.qubo)

    def __iter__(self):
        return iter(self.qubo)

    def __getitem__(self, key):
        return self.qubo[key]


QdAnnIR = QdAnnealingIR
