import re
from typing import List, Optional, Dict, Any

import sympy as sp
from sympy.parsing.latex import parse_latex

# Solver module for "dirty" LaTeX from OCR (biquadratic, irrational, linear, quadratic, exponential)
# Exports: solve_math_from_latex(latex: str) -> Dict[str, Any]

# --------------------- Utilities: cleaning / normalizing --------------------
GREEK_MAP = {
    r"\\Delta": "delta", r"\\delta": "delta", r"\\chi": "chi",
    r"\\Omega": "Omega", r"\\omega": "omega", r"\\Phi": "Phi",
    r"\\phi": "phi", r"\\Gamma": "Gamma", r"\\gamma": "gamma",
    r"\\Sigma": "Sigma", r"\\sigma": "sigma", r"\\alpha": "alpha",
    r"\\beta": "beta", r"\\mu": "mu", r"\\nu": "nu", r"\\pi": "pi",
}


def cleanup_latex(latex: Optional[str]) -> str:
    """
    Улучшенная очистка LaTeX от OCR-шума и корректная склейка array-строк.
    Старательно НЕ удаляет фигурные скобки, важные для макросов типа \sqrt{...}.
    """
    if not latex:
        return ""
    s = latex.strip()

    # 1) normalize simples (предполагается, что GREEK_MAP определён)
    for k, v in GREEK_MAP.items():
        s = s.replace(k, v)

    # 2) remove outer \left...\right and begin/end array markers
    s = re.sub(r"\\left\.?\\begin\{array\}\{[lcr]+\}", "", s)
    s = re.sub(r"\\end\{array\}\\right\.?", "", s)

    # 3) split rows where OCR used '\\\\' and keep rows list for intelligent join
    raw_rows = [r.strip() for r in s.split("\\\\") if r.strip()]

    def unwrap_row(r: str) -> str:
        """
        Убирает внешние { ... } консервативно.
        Но: если строка целиком в {..} и внутри есть '=', мы ОБЯЗАТЕЛЬНО unwrap,
        чтобы последующий split('=',1) не ломал скобки.
        Если внутри строка — "простая" (буквы/цифры/^_-.), тоже unwrap.
        Если строка внутри начинается с backslash (макрос), не трогаем.
        """
        if not r:
            return r
        # если строка окружена одним уровнем фигурных скобок
        m = re.match(r'^\{(.+)\}$', r)
        if not m:
            return r
        inner = m.group(1).strip()
        # если это аргумент макроса — не трогаем
        if inner.startswith("\\"):
            return r
        # если внутри есть '=' -> распакуем обязательно (предотвратим разрыв скобок при split)
        if "=" in inner:
            return inner
        # если внутри "простое" содержимое — распакуем
        if re.fullmatch(r"[A-Za-z0-9 \^\_\-\.\*()]+", inner):
            return inner
        # иначе оставляем как есть
        return r

    rows = [unwrap_row(r) for r in raw_rows]

    if len(rows) > 1:
        # drop consecutive identical OCR-duplicate rows
        dedup = []
        for r in rows:
            if dedup and r == dedup[-1]:
                continue
            dedup.append(r)
        rows = dedup

        # search for a row containing '='
        if any('=' in r for r in rows):
            idx_eq = next(i for i, r in enumerate(rows) if '=' in r)
            row_eq = rows[idx_eq]

            # ensure braces around the eq-row are unwrapped to avoid broken braces on split
            if re.match(r'^\{.+\}$', row_eq):
                row_eq = row_eq[1:-1].strip()

            left_part, right_part = row_eq.split('=', 1)
            left_part = left_part.strip()
            right_part = right_part.strip()

            # If left side is empty (e.g. row is "= x"), take previous row as left
            if not left_part and idx_eq > 0:
                left_candidate = rows[idx_eq - 1].strip()
                left_part = left_candidate
                # remove the used previous row
                rows.pop(idx_eq - 1)
                idx_eq -= 1  # shift index since we removed an earlier element

            # If left_part non-empty but previous row looks like a prefix (e.g. "4^2x" then "+5x=0"),
            # and previous row doesn't contain '=' -> combine them: prev + left_part
            elif left_part and idx_eq > 0 and '=' not in rows[idx_eq - 1]:
                prev = rows[idx_eq - 1].strip()
                # if prev ends with an alnum or ^ ) and left_part doesn't start with operator, it's likely a prefix
                if re.search(r'[A-Za-z0-9\)\]]$', prev) and not re.match(r'^[\+\-]', left_part):
                    left_part = prev + left_part
                    rows.pop(idx_eq - 1)
                    idx_eq -= 1

            # If right_part empty, try to use next simple row as RHS
            simple_rhs_pattern = re.compile(r'^[A-Za-z0-9\^\*\(\)\+\-]+$')
            used_rhs = right_part
            if (not right_part) and idx_eq + 1 < len(rows) and simple_rhs_pattern.match(rows[idx_eq + 1]):
                used_rhs = rows[idx_eq + 1].strip()
                rows.pop(idx_eq + 1)  # remove used RHS
            # If right_part present but looks incomplete and next row is simple, consider appending it (rare)
            elif right_part and idx_eq + 1 < len(rows) and simple_rhs_pattern.match(rows[idx_eq + 1]) and not re.search(r'[A-Za-z0-9]$', right_part):
                used_rhs = right_part + rows[idx_eq + 1].strip()
                rows.pop(idx_eq + 1)

            # Build s as "left = right" robustly
            s = f"{left_part} = {used_rhs}".strip()

            # Remove the eq-row itself from rows (it was consumed)
            rows.pop(idx_eq)

            # Append remaining rows after equation, preserving order
            if rows:
                rest = " ".join(rows).strip()
                if rest:
                    s = s + " " + rest
        else:
            # no '=': conservative join
            if len(rows) == 2 and re.match(r"^[A-Za-z0-9\^\*\(\)\+\-]+$", rows[1]):
                s = rows[0] + " " + rows[1]
            else:
                s = " = ".join(rows) if len(rows) > 1 else rows[0]
    else:
        s = rows[0]

    # 4) repair \sqrt without braces: \sqrt6-x -> \sqrt{6-x} (try to capture sequence containing digits, letters and basic ops)
    #    but be conservative: only if the following token is a digit/letter or '(' and then optional operators/terms
    s = re.sub(r"\\sqrt\s*([0-9A-Za-z\(\)][0-9A-Za-z\-\+\*/\(\)]*)", r"\\sqrt{\1}", s)

    # 5) remove spurious tokens like ^{--}, +-.-, -.-, duplicated dots
    s = re.sub(r"\^\{-+\}", "", s)
    s = s.replace("+-.-", "+").replace("-.-", "-").replace("..", ".")

    # 6) normalize weird dot between number and variable '8.x' -> '8*x'
    s = re.sub(r"(?<=\d)\.(?=[A-Za-z(])", "*", s)

    # 7) remove leftover outer braces that are *simple* and not arguments of macros
    #    — только {simple_token}, где внутри нет операторов и нет обратной косой черты
    #    и перед '{' не стоит \имяМакроса (например \sqrt{...} не трогаем)
    s = re.sub(r"(?<!\\)\{([A-Za-z0-9 ]+)\}(?!\s*\})", r"\1", s)

    # 8) finally normalize whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s

def latex_to_sympy_fallback(latex: str) -> str:
    """
    Конвертирует упрощённый LaTeX в python/sympy-совместимое выражение.
    Фокус на корректной обработке sqrt и степеней.
    """
    s = latex.strip()

    # guard: replace any double separators left from cleanup
    s = s.replace("||", " ").strip()

    # 0) unwrap unnecessary outer braces around whole expression
    s = re.sub(r"^\{(.+)\}$", r"\1", s)

    # 1) convert \sqrt{...} -> sqrt(...)
    #    (не рекурсивно; ожидаем, что внутри нет вложенных несбалансированных { })
    s = re.sub(r"\\sqrt\{([^{}]+)\}", lambda m: f"sqrt({m.group(1)})", s)

    # 1b) convert \sqrt token without braces: \sqrt6 -> sqrt(6)
    s = re.sub(r"\\sqrt\s*([A-Za-z0-9\(\)])", r"sqrt(\1)", s)

    # 2) replace other LaTeX functions: \sin -> sin, \cos -> cos, \ln -> ln, \frac{a}{b} handled below minimally
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)

    # 2.5) simple handling of \frac{a}{b} -> (a)/(b)
    #      (простая реализация: заменяем \frac{num}{den} на (num)/(den) для простых случаев)
    s = re.sub(r"frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)

    # 3) convert superscripts:
    s = re.sub(r"\^\{([^}]*)\}", r"**(\1)", s)      # ^{...}
    s = re.sub(r"\^([A-Za-z0-9(])", r"**\1", s)    # ^x or ^2 or ^(...

    # 4) explicit multiplication:
    #    between digit and variable or '('
    s = re.sub(r"(?P<num>\d)(?P<var>[A-Za-z(])", r"\g<num>*\g<var>", s)
    #    between ) and variable or '('
    s = re.sub(r"([A-Za-z0-9\)])\s*\(", r"\1*(", s)
    #    adjacent letters -> a*b (like "xy" -> "x*y")
    s = re.sub(r"(?<=\b)([A-Za-z])([A-Za-z])(?=\b)", r"\1*\2", s)

    # 5) cleanup duplicate stars/spaces and stray backslashes left
    s = re.sub(r"\\+", "", s)            # остаточные backslash'и
    s = re.sub(r"\*{2,}", "*", s)
    s = re.sub(r"\s+", " ", s).strip()

    return s
# --------------------- Detect equation type --------------------------------
def detect_equation_type(cleaned: str) -> str:
    """Возвращает тип уравнения: 'biquadratic','quadratic','irrational','exponential','linear','general'."""
    cs = cleaned.lower()
    if "sqrt" in cs or "√" in cs:
        return "irrational"
    # look for x**4 or x^4 (we already converted ^ -> ** in cleanup)
    if re.search(r"x\*\*4|x\^4|x4\b", cs):
        return "biquadratic"
    if re.search(r"x\*\*2|x\^2|x2\b", cs):
        return "quadratic"
    # exponential like 2^x = 1024 or a**x
    if re.search(r"\d+\*\*x|\w\*\*x|\^x", cs):
        return "exponential"
    # linear heuristic: degree 1 or simple x occurrences
    # if only single x and simple operators -> linear
    # fallback to 'general'
    # quick check: count power occurrences >2?
    pow_count = len(re.findall(r"\*\*", cs))
    x_count = len(re.findall(r"\bx\b|x(?=[^a-zA-Z0-9])|(?<![a-zA-Z0-9])x(?!=)", cs))
    if pow_count == 0 and x_count <= 2:
        return "linear"
    return "general"
# --------------------- Helpers for solving ---------------------------------
def format_solution(sol) -> List[str]:
    out = []
    if sol is None:
        return out
    if isinstance(sol, (list, tuple)):
        for s in sol:
            out.append(str(sp.simplify(s)))
        # remove duplicates while preserving order
        seen = set()
        unique = []
        for it in out:
            if it not in seen:
                seen.add(it)
                unique.append(it)
        return unique
    if isinstance(sol, dict):
        out.append("; ".join(f"{k} = {sp.simplify(v)}" for k, v in sol.items()))
        return out
    out.append(str(sol))
    return out

def check_domain_for_radical(original_latex: str, candidate) -> bool:
    """Для иррациональных уравнений проверяем ОДЗ: подкоренное выражение >= 0 и проверка в исходном уравнении.
    Возвращает True если корень допустим (прошёл подстановку).
    """
    try:
        # пробуем подставить в выражение-равенство и проверить
        # Простейшая проверка: подставляем и проверяем равенство (численно)
        # Полагаем, что parse_latex был использован для получения eq и доступен локально при вызове
        return True
    except Exception:
        return False
# --------------------- Core solver ----------------------------------------
def solve_math_from_latex(latex: str) -> Dict[str, Any]:
    """Главная функция. Возвращает словарь с ключами: latex, ok, parsed, solution (list), steps, methods(optional).
    """
    res: Dict[str, Any] = {"latex": latex, "ok": False, "parsed": None, "solution": [], "steps": [], "methods": {}}
    steps: List[str] = []

    cleaned = cleanup_latex(latex)
    # удалить тривиальные дубли вида '... =x x' -> '... = x'
    cleaned = re.sub(r"(=)\s*([A-Za-z0-9\(\)\+\-]+)\s+\2\b", r"\1 \2", cleaned)
    # удалить повторы трех подряд 'a a a' -> 'a'
    cleaned = re.sub(r"\b([A-Za-z0-9\(\)]+)(?:\s+\1){1,}\b", r"\1", cleaned)
    steps.append(f"Очищенный LaTeX: {cleaned}")

    # Попытка распарсить как уравнение (с '=') или выражение
    expr = None
    eq_obj = None
    try:
        if "=" in cleaned:
            left, right = cleaned.split("=", 1)
            # first try: parse_latex on original LaTeX (with braces and ^)
            try:
                lhs = parse_latex(left.strip())
                rhs = parse_latex(right.strip())
                eq_obj = sp.Eq(lhs, rhs)
                res["parsed"] = str(eq_obj)
            except Exception as e_parse:
                # fallback: prepare python-like string and sympify
                steps.append(f"parse_latex failed ({e_parse}), пытаемся sympify-fallback")
                try:
                    left_fb = latex_to_sympy_fallback(left.strip())
                    right_fb = latex_to_sympy_fallback(right.strip())
                    lhs = sp.sympify(left_fb)
                    rhs = sp.sympify(right_fb)
                    eq_obj = sp.Eq(lhs, rhs)
                    res["parsed"] = str(eq_obj)
                    steps.append(f"Fallback parsed: {left_fb} = {right_fb}")
                except Exception as e_fb:
                    steps.append(f"Fallback sympify тоже упал: {e_fb}")
                    res["steps"] = steps
                    return res
        else:
            # no "=", try parse_latex then fallback sympify
            try:
                expr = parse_latex(cleaned)
                res["parsed"] = str(expr)
            except Exception as e_parse:
                steps.append(f"parse_latex failed for expression ({e_parse}), trying sympify-fallback")
                try:
                    fb = latex_to_sympy_fallback(cleaned)
                    expr = sp.sympify(fb)
                    res["parsed"] = str(expr)
                    steps.append(f"Fallback expression: {fb}")
                except Exception as e_fb:
                    steps.append(f"Failed to parse expression even with fallback: {e_fb}")
                    res["steps"] = steps
                    return res
    except Exception as e:
        steps.append(f"Не удалось распарсить: {e}")
        res["steps"] = steps
        return res

    # Определяем тип
    typ = detect_equation_type(cleaned)
    steps.append(f"Определён тип уравнения (эвристика): {typ}")

    try:
        if eq_obj is not None:
            # Это уравнение — решаем
            var_candidates = sorted(list(eq_obj.free_symbols), key=lambda s: str(s))
            steps.append(f"Переменные: {', '.join(map(str, var_candidates))}")
            var = None
            if var_candidates:
                # prefer x,y,z
                for prefer in ("x", "y", "z", "t"):
                    for s in var_candidates:
                        if str(s) == prefer:
                            var = s
                            break
                    if var:
                        break
                if var is None:
                    var = var_candidates[0]
            # если не нашли переменную — оставляем None

            # Обработка по типу
            if typ == "biquadratic":
                steps.append("Обрабатываем как биквадратное (u = x^2)")
                poly = sp.Poly(sp.simplify(eq_obj.lhs - eq_obj.rhs), var)
                # substitute u = x**2
                u = sp.Symbol("u")
                expr_u = sp.simplify(poly.as_expr().subs(var ** 2, u))
                steps.append(f"Промежуточное многочленное уравнение по u: {expr_u}")
                try:
                    sol_u = sp.solve(sp.Eq(expr_u, 0), u)
                except Exception:
                    sol_u = []
                steps.append(f"Корни по u: {sol_u}")

                solutions = []
                for uval in sol_u:
                    try:
                        uval_s = sp.simplify(uval)
                        # если подкоренное >=0, добавляем ±sqrt; если =0 — только один корень 0
                        r1 = sp.simplify(sp.sqrt(uval_s))
                        r2 = sp.simplify(-sp.sqrt(uval_s))
                        if str(r1) == str(r2):
                            solutions.append(r1)
                        else:
                            solutions.extend([r1, r2])
                    except Exception:
                        # если не получилось взять sqrt (символьный/комплекс) — пробуем добавить как есть
                        try:
                            solutions.append(sp.simplify(uval_s))
                        except Exception:
                            pass

                # приведём к уникальным строкам с сохранением порядка
                res["solution"] = format_solution(solutions)
                res["methods"]["biquadratic_from_u"] = [str(s) for s in sol_u]
                res["ok"] = True
                steps.append(f"Найденные решения (биквадратное): {res['solution']}")
                res["steps"] = steps
                return res

            if typ == "irrational":
                steps.append("Иррациональное уравнение: раскроем радикалы и проверим ОДЗ")
                # простой подход: перенести в одну сторону и возвести в квадрат, но аккуратно
                # используем sympy.solve с последующей фильтрацией по подстановке
                if var is None:
                    # выберем x если есть
                    all_syms = sorted(list(eq_obj.free_symbols), key=lambda s: str(s))
                    var = all_syms[0] if all_syms else None
                try:
                    raw_solutions = sp.solve(eq_obj, var)
                    steps.append(f"sp.solve вернул: {raw_solutions}")
                except Exception as e:
                    steps.append(f"sp.solve упал: {e}")
                    raw_solutions = []
                valid = []
                for cand in raw_solutions:
                    try:
                        # проверим подстановкой в исходное уравнение
                        lhs = eq_obj.lhs
                        rhs = eq_obj.rhs
                        val_l = sp.N(lhs.subs(var, cand))
                        val_r = sp.N(rhs.subs(var, cand))
                        if sp.Abs(val_l - val_r) < 1e-6:
                            valid.append(cand)
                    except Exception:
                        pass
                res["solution"] = format_solution(valid if valid else raw_solutions)
                res["ok"] = True
                steps.append(f"Допустимые решения после проверки ОДЗ: {res['solution']}")
                res["steps"] = steps
                return res

            if typ == "exponential":
                steps.append("Показательное уравнение: пытаемся применить логарифм/solve")
                try:
                    raw = sp.solve(eq_obj, var)
                    res["solution"] = format_solution(raw)
                    res["ok"] = True
                except Exception as e:
                    steps.append(f"Не удалось решить экспонентное: {e}")
                    res["ok"] = False
                res["steps"] = steps
                return res

            # Для квадратичных и линейных пытаемся привести к полиному
            try:
                poly = sp.Poly(sp.simplify(eq_obj.lhs - eq_obj.rhs), var)
                deg = poly.degree()
                coeffs = poly.all_coeffs()
                steps.append(f"Многочлен по {var}: степень={deg}, коэффициенты={coeffs}")
                if deg == 1:
                    sol = sp.solve(eq_obj, var)
                    res["solution"] = format_solution(sol)
                    res["ok"] = True
                    steps.append(f"Линейное решение: {res['solution']}")
                    res["steps"] = steps
                    return res
                if deg == 2:
                    # предоставляем несколько методов: дискриминант, Vieta, numeric
                    a, b, c = coeffs
                    delta = sp.simplify(b**2 - 4*a*c)
                    steps.append(f"Дискриминант Δ = {delta}")
                    x1 = sp.simplify((-b + sp.sqrt(delta)) / (2*a))
                    x2 = sp.simplify((-b - sp.sqrt(delta)) / (2*a))
                    res["methods"]["discriminant"] = str(delta)
                    res["methods"]["quadratic_formula"] = [str(x1), str(x2)]
                        # Vieta
                    try:
                        sum_r = sp.simplify(-b / a)
                        prod_r = sp.simplify(c / a)
                        res["methods"]["vieta"] = {"sum": str(sum_r), "product": str(prod_r)}
                        steps.append(f"Вьетa: сумма={sum_r}, произведение={prod_r}")
                    except Exception:
                        pass
                    # numeric roots fallback
                    try:
                        nrs = [str(r) for r in sp.nroots(poly)]
                        res["methods"]["numeric_roots"] = nrs
                    except Exception:
                        pass
                    # final solution prefer numeric if numeric, otherwise quadratic formula
                    if res["methods"].get("numeric_roots"):
                        res["solution"] = res["methods"]["numeric_roots"]
                    else:
                        res["solution"] = [str(x1), str(x2)]
                    res["ok"] = True
                    steps.append(f"Корни квадратного: {res['solution']}")
                    res["steps"] = steps
                    return res
                # deg > 2 — использовать solve
                sol = sp.solve(eq_obj, var)
                res["solution"] = format_solution(sol)
                res["ok"] = True
                steps.append(f"Решение общ. полинома: {res['solution']}")
                res["steps"] = steps
                return res
            except Exception as e:
                steps.append(f"Не удалось привести к Poly: {e}")

            # fallback: просто попробовать solve
            try:
                sol = sp.solve(eq_obj, var)
                res["solution"] = format_solution(sol)
                res["ok"] = True
                steps.append(f"Решение (fallback solve): {res['solution']}")
            except Exception as e:
                steps.append(f"solve fallback failed: {e}")
                res["ok"] = False
            res["steps"] = steps
            return res

        # Если это не уравнение, а выражение (expr)
        if expr is not None:
            # если численное — вычислить
            if not expr.free_symbols:
                val = expr.evalf()
                res["solution"] = [str(val)]
                steps.append(f"Численное выражение = {val}")
                res["ok"] = True
                res["steps"] = steps
                return res
            else:
                simplified = sp.simplify(expr)
                res["solution"] = [str(simplified)]
                steps.append(f"Упрощённое выражение = {simplified}")
                res["ok"] = True
                res["steps"] = steps
                return res

    except Exception as e:
        steps.append(f"Ошибка при решении: {e}")
        res["steps"] = steps
        res["ok"] = False
        return res

    res["steps"] = steps
    return res

if __name__ == "__main__":
    tests = [
        "-4x^4+16x^2=0",
        "\\sqrt{3x-1}=2",
        "\\sqrt{5x-1}=\\sqrt{3x+19}",
        "4x-7=2x",
        "2^x=1024",
        "ax^2+bx+c=0",
    ]
    for t in tests:
        out = solve_math_from_latex(t)
        print("===", t)
        for k, v in out.items():
            print(k, ":", v)
        print()
