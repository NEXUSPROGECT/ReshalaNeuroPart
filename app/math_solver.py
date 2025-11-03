# math_solver.py
import re
import sympy as sp
from sympy.parsing.latex import parse_latex
from typing import List, Union

# --- Utility helpers -------------------------------------------------------
CST_REPLACE = [
    (r"\\mathrm\{([^}]*)\}", r"\1"),    # \mathrm{...} -> ...
    (r"\\textstyle", ""),
    (r"\\displaystyle", ""),
    (r"\\!|\\,|\\;|\\:|\\ ", ""),       # spacing commands
    (r"\\left", ""), (r"\\right", ""),
    (r"\\,", ""), (r"\\qquad", ""),
    (r"\\overline\{([^}]*)\}", r"\1"),
    (r"\\operatorname\{([^}]*)\}", r"\1"),
    (r"\\vphantom\{[^}]*\}", ""),
    (r"\\displaystyle", ""),
    (r"\^{ }", "^"),
]

REMOVE_COMMANDS_RE = re.compile(r"\\(mid|mp|bigvee|stackrel|longrightarrow|leftrightarrow|bigcup|mathcal|slash|sb|sp|backslash|slash|mathrm|textstyle|top|bot|_|\{|\})")

GREEK_MAP = {
    r"\Delta": "a", r"\delta": "delta", r"\chi": "x", r"\Omega": "Omega",
    r"\omega": "omega", r"\Phi": "Phi", r"\phi": "phi", r"\Gamma": "Gamma",
    r"\gamma": "gamma", r"\Sigma": "Sigma", r"\sigma": "sigma", r"\alpha": "alpha",
    r"\beta": "beta", r"\mu": "mu", r"\nu": "nu", r"\pi": "pi"
}

# команды, которые просто нужно удалить (форматирование)
REMOVE_CMDS = [r"\mathrm", r"\textstyle", r"\displaystyle", r"\mathbf", r"\mathcal"]

def clean_latex_improved(latex: str) -> str:
    s = latex.strip()

    # 1) Простые замены греческих символов и часто встречающихся команд:
    for k, v in GREEK_MAP.items():
        s = s.replace(k, v)

    # Заменить \mathrm{...} и т.п. на содержимое (удаляем команды вокруг текста)
    s = re.sub(r"\\(mathrm|mathbf|mathcal|operatorname)\{([^}]*)\}", r"\2", s)

    # 2) Особая эвристика для \times:
    # Если \times идет после цифры и дальше не цифра => часто это 'x' (переменная)
    s = re.sub(r"(\d)\\times(?=\D|$)", r"\1x", s)
    # Иначе обычный символ умножения -> '*'
    s = s.replace(r"\times", "*")

    # 3) Удалить служебные команды и лишние пробелы
    s = re.sub(r"\\(left|right|,|!|;|:|\s)+", "", s)
    s = re.sub(r"\\(quad|qquad|,|, )", " ", s)
    s = re.sub(r"\s+", " ", s)

    # 4) Убрать фигурные скобки, но аккуратно ( {} -> '')
    s = s.replace("{", "").replace("}", "")

    # 5) Перевести карет ^ в ** для случая fallback-сympify (в parse_latex не повредит)
    s = s.replace("^", "**")

    # 6) Вставить явный оператор умножения между числом и переменной:
    #  2x -> 2*x, bx -> b*x (чтобы sympify не ломался)
    # но не трогать случаи function(x) — для этого не добавляем * перед '('
    s = re.sub(r"(?P<num>\d)(?P<var>[A-Za-z])", r"\g<num>*\g<var>", s)
    # добавить * между переменными, если они однобуквенные подряд: 'ab' -> 'a*b'
    s = re.sub(r"(?<![a-zA-Z])([a-zA-Z])([a-zA-Z])(?![a-zA-Z])", r"\1*\2", s)
    # также: буква сразу за скобкой справа: ')x' -> ')*x'
    s = re.sub(r"\)(?=[A-Za-z0-9])", r")*", s)
    # убрать повторяющиеся звездочки
    s = re.sub(r"\*{2,}", "*", s)

    # 7) Удаляем остаточные явно мусорные команды (типа \backslash, \mp, \mid и т.п.)
    s = re.sub(r"\\(backslash|mp|mid|bigvee|stackrel|longrightarrow|leftrightarrow|bigcup|slash|sb|sp|vphantom|to|rightarrow)\b", "", s)

    # финальная очистка пробелов
    s = re.sub(r"\s+", " ", s).strip()
    return s

def choose_variable_to_solve(symbols: List[sp.Symbol]) -> Union[sp.Symbol, None]:
    """Эвристика: выбрать x/y/z прежде чем параметры a,b,c,..."""
    if not symbols:
        return None
    names = {str(s): s for s in symbols}
    # prefer common unknowns in this order
    prefer = ["x", "y", "z", "t"]
    for p in prefer:
        if p in names:
            return names[p]
    # otherwise choose first single-letter lowercase (likely unknown)
    for n, s in names.items():
        if len(n) == 1 and n.islower():
            return s
    # otherwise return first symbol
    return list(symbols)[0]

def format_solution(sol) -> List[str]:
    """Привести решение sympy к удобному списку строк.
       sol может быть:
         - список корней [r1, r2]
         - словарь {x: val, y: val}
         - список словарей (для систем)
         - пусто
    """
    out = []
    if sol is None or sol == []:
        return out
    # list of dicts (systems)
    if isinstance(sol, list) and sol and isinstance(sol[0], dict):
        for d in sol:
            lines = []
            for k, v in d.items():
                lines.append(f"{k} = {sp.simplify(v)}")
            out.append("; ".join(lines))
        return out
    # list of expressions (solutions for single eq)
    if isinstance(sol, (list, tuple)):
        for s in sol:
            out.append(str(sp.simplify(s)))
        return out
    # dict for single solution (sympy sometimes returns dict)
    if isinstance(sol, dict):
        lines = [f"{k} = {sp.simplify(v)}" for k, v in sol.items()]
        out.append("; ".join(lines))
        return out
    # fallback
    out.append(str(sol))
    return out

# --- Main function ---------------------------------------------------------
def solve_math_from_latex(latex: str) -> dict:
    """
    Принимает LaTeX-строку и возвращает JSON-словарь:
    {
      "latex": исходная строка,
      "ok": bool,
      "parsed": строка с sympy-выражением (или None),
      "solution": [список строк-решений],
      "steps": [шаги в человекочитаемом виде]
    }
    Поддерживает: уравнения (включая системы), алгебраические выражения,
    производные, интегралы (определённые/неопределённые), численные выражения.
    """
    result = {"latex": latex, "ok": False, "parsed": None, "solution": [], "steps": []}
    steps = []

    # 1) очистка входа
    cleaned = clean_latex_improved(latex)
    steps.append(f"Очищенный LaTeX: {cleaned!s}")

    try:
        if "=" in cleaned:
            left_raw, right_raw = cleaned.split("=", 1)
            lhs = parse_latex(left_raw.strip())
            rhs = parse_latex(right_raw.strip())
            expr = sp.Eq(lhs, rhs)
            result["parsed"] = str(expr)
        else:
            # сначала пробуем parse_latex (лучше для сложной математики)
            try:
                expr = parse_latex(cleaned)
                result["parsed"] = str(expr)
            except Exception:
                # если parse_latex не прошёл — делаем fallback: sympify(cleaned)
                # но перед sympify дополнительно заменяем x^y -> x**y и т.п. (сделано выше)
                expr = sp.sympify(cleaned, evaluate=True)
                result["parsed"] = str(expr)
    except Exception as e:
        # оставляем прежнюю логику, но с более информативной ошибкой
        result["steps"] = steps + [f"Не удалось распарсить выражение: {e}"]
        result["ok"] = False
        return result

    # 3) Определяем тип выражения и решаем
    try:
        # уравнение (sp.Eq)
        if isinstance(expr, sp.Equality):
            # собираем переменные
            variables = sorted(list(expr.free_symbols), key=lambda s: str(s))
            steps.append(f"Найдено уравнение. Переменные в уравнении: {', '.join(map(str, variables)) or 'нет'}")

            # эвристика: выбрать 'x' или первую подходящую переменную
            var = choose_variable_to_solve(variables)
            if var is None:
                steps.append("Переменных для решения не найдено — пробуем численное упрощение.")
                # если обе стороны числовые, вычислим значение слева-справа
                simplified_diff = sp.simplify(expr.lhs - expr.rhs)
                if not simplified_diff.free_symbols:
                    val = simplified_diff.evalf()
                    steps.append(f"Выражение не содержит переменных. Значение lhs - rhs = {val}")
                    result["solution"] = [str(val)]
                    result["ok"] = True
                    result["steps"] = steps
                    return result
                else:
                    result["steps"] = steps
                    result["ok"] = False
                    return result

            steps.append(f"Эвристически выбрана переменная для решения: {var}")

            # решение
            sol = sp.solve(expr, var, dict=False)
            # если система с параметрами: sol может быть [] но можно попытаться использовать solveset
            if sol == []:
                # для случая вида ax^2+bx+c=0 sympy возвращает [] при символических a,b,c; попробуем roots/solve_univariate_...
                try:
                    poly = sp.Poly(sp.simplify(expr.lhs - expr.rhs), var)
                    if poly.degree() >= 1:
                        steps.append(f"Приводим к многочлену по {var} и ищем корни.")
                        roots = sp.nroots(poly) if not poly.degree().has(Symbol) else None
                except Exception:
                    roots = None
                # не пологаемся на roots для символических, просто используем general solution via solveset
                try:
                    ss = sp.solveset(expr, var)
                    if ss is not None:
                        sol = list(ss)
                except Exception:
                    pass

            # Форматирование шагов для квадратичных уравнений
            try:
                poly = sp.Poly(expr.lhs - expr.rhs, var)
                if poly.is_poly:
                    deg = poly.degree()
                    coeffs = poly.all_coeffs()
                    steps.append(f"Многочлен по {var}: степень = {deg}, коэффициенты = {coeffs}")
                    if deg == 2:
                        a, b, c = coeffs
                        delta = sp.simplify(b**2 - 4*a*c)
                        steps.append(f"Вычисляем дискриминант Δ = b^2 - 4ac = {sp.simplify(delta)}")
                        root1 = sp.simplify((-b + sp.sqrt(delta)) / (2*a))
                        root2 = sp.simplify((-b - sp.sqrt(delta)) / (2*a))
                        steps.append(f"Корни (формулы): x1 = {root1}, x2 = {root2}")
                        sol = [root1, root2]
            except Exception:
                pass

            result["solution"] = format_solution(sol)
            if not result["solution"]:
                steps.append("Решений не найдено (пустой результат).")
            else:
                steps.append(f"Найденные решения: {result['solution']}")
            result["ok"] = True
            result["steps"] = steps
            return result

        # производная: sympy Derivative
        if isinstance(expr, sp.Derivative):
            vars_ = expr.variables
            steps.append(f"Найден Derivative, переменные: {', '.join(map(str, vars_))}")
            deriv = expr.doit()
            steps.append(f"Вычисленная производная: {deriv}")
            result["solution"] = [str(sp.simplify(deriv))]
            result["ok"] = True
            result["steps"] = steps
            return result

        # интеграл
        if isinstance(expr, sp.Integral):
            # определённый или неопределённый?
            limits = expr.limits
            if limits and any(len(l) > 1 for l in limits):
                steps.append(f"Найден определённый интеграл с пределами: {limits}")
                integ = expr.doit()
                steps.append(f"Значение интеграла: {integ}")
                result["solution"] = [str(sp.simplify(integ))]
            else:
                var_list = [v for v in expr.variables]
                steps.append(f"Найден неопределённый интеграл по: {', '.join(map(str, var_list))}")
                integ = expr.doit()
                # добавить + C
                result["solution"] = [str(sp.simplify(integ)) + " + C"]
                steps.append(f"Результат интегрирования (неопределённый): {result['solution'][0]}")
            result["ok"] = True
            result["steps"] = steps
            return result

        # общие выражения: численные или алгебраические (упрощение)
        if isinstance(expr, sp.Expr):
            free_vars = list(expr.free_symbols)
            if free_vars:
                simplified = sp.simplify(expr)
                steps.append(f"Выражение содержит переменные: {', '.join(map(str, free_vars))}")
                steps.append(f"Упрощённое выражение: {simplified}")
                # если многочлен — показать коэффициенты по основной переменной
                try:
                    poly = sp.Poly(simplified, free_vars[0])
                    if poly.is_poly:
                        steps.append(f"Коэффициенты многочлена по {free_vars[0]}: {poly.all_coeffs()}")
                except Exception:
                    pass
                result["solution"] = [str(simplified)]
            else:
                # численное выражение — вычислить
                val = expr.evalf()
                steps.append(f"Численное выражение, значение: {val}")
                result["solution"] = [str(val)]
            result["ok"] = True
            result["steps"] = steps
            return result

        # fallback
        result["steps"] = steps + [f"Тип выражения не распознан ({type(expr)})."]
        result["ok"] = False
        return result

    except Exception as e:
        result["steps"] = steps + [f"Ошибка при решении: {e}"]
        result["ok"] = False
        return result


if __name__ == "__main__":
    tests = [
        r"ax^2 + bx + c = 0",
        r"\Delta\chi^{2}+\mathrm{bx}+\mathrm{G}=0",
        r"\Omega\times^{2}+\mathrm{bx}+\mathrm{G}=0",
        r"5 - 6x = -5x + 1",
        r"\int x^{5} dx",
        r"\int{\frac{dx}{\sqrt{3-2x^{2}}}}",
        r"\frac{d}{dx} x^2 + 3*x"
    ]
    for t in tests:
        print("INPUT:", t)
        out = solve_math_from_latex(t)
        import json
        print(json.dumps(out, ensure_ascii=False, indent=2))
        print("---------")
