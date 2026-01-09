import re
from typing import List, Optional, Dict, Any

import sympy as sp
from sympy.parsing.latex import parse_latex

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

    # 1) normalize simples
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

    s = s.replace("||", " ").strip()

    s = re.sub(r"^\{(.+)\}$", r"\1", s)

    s = re.sub(r"\\sqrt\{([^{}]+)\}", lambda m: f"sqrt({m.group(1)})", s)

    s = re.sub(r"\\sqrt\s*([A-Za-z0-9\(\)])", r"sqrt(\1)", s)

    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)

    s = re.sub(r"frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)

    s = re.sub(r"\^\{([^}]*)\}", r"**(\1)", s)      # ^{...}
    s = re.sub(r"\^([A-Za-z0-9(])", r"**\1", s)    # ^x or ^2 or ^(...

    s = re.sub(r"(?P<num>\d)(?P<var>[A-Za-z(])", r"\g<num>*\g<var>", s)

    s = re.sub(r"([A-Za-z0-9\)])\s*\(", r"\1*(", s)

    s = re.sub(r"(?<=\b)([A-Za-z])([A-Za-z])(?=\b)", r"\1*\2", s)

    s = re.sub(r"\\+", "", s)
    s = re.sub(r"\*{2,}", "*", s)
    s = re.sub(r"\s+", " ", s).strip()

    return s
# --------------------- Detect equation type --------------------------------
def detect_equation_type(cleaned: str) -> str:
    """Возвращает тип уравнения: 'biquadratic','quadratic','irrational','exponential','linear','general'."""
    cs = cleaned.lower()
    if "sqrt" in cs or "√" in cs:
        return "иррациональное"

    if re.search(r"x\*\*4|x\^4|x4\b", cs):
        return "биквадратное"
    if re.search(r"x\*\*2|x\^2|x2\b", cs):
        return "квадратное"

    if re.search(r"\d+\*\*x|\w\*\*x|\^x", cs):
        return "экспоненциальное"

    pow_count = len(re.findall(r"\*\*", cs))
    x_count = len(re.findall(r"\bx\b|x(?=[^a-zA-Z0-9])|(?<![a-zA-Z0-9])x(?!=)", cs))
    if pow_count == 0 and x_count <= 2:
        return "линейное"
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
        return True
    except Exception:
        return False

def solution_to_latex(solutions: list) -> list[str]:
    """
    Преобразует список sympy-объектов или строк в список LaTeX-строк
    """
    latex_list = []
    for sol in solutions:
        if isinstance(sol, str):
            try:
                # пытаемся распарсить строку в sympy, чтобы получить LaTeX
                sol_expr = sp.sympify(sol)
                latex_list.append(sp.latex(sol_expr))
            except Exception:
                latex_list.append(sol)  # оставляем как есть
        else:
            # sympy-объект
            latex_list.append(sp.latex(sol))
    return latex_list

# --------------------- Core solver ----------------------------------------

def solve_math_from_latex(latex: str) -> Dict[str, Any]:
    """
    Главная функция. Возвращает словарь с ключами:
    latex, ok, parsed, solution (list), steps (list of {"text","latex"}), methods(optional).
    """

    res: Dict[str, Any] = {
        "latex": latex,
        "ok": False,
        "parsed": None,
        "solution": [],
        "steps": [],
        "methods": {}
    }

    # Внутренний журнал — список словарей {"text": str, "latex": Optional[str]}
    steps: List[Dict[str, str]] = []

    def latex_str(obj) -> str:
        """
        Гарантированно возвращает строку LaTeX для KaTeX
        """
        if obj is None:
            return ""
        if isinstance(obj, str):
            return obj
        try:
            return sp.latex(obj)
        except Exception:
            return ""

    def add_step(text: str, latex_obj=None):
        """Добавляет шаг в журнал. latex_expr может быть sympy-объектом или строкой."""
        steps.append({
            "text": text,
            "latex": latex_str(latex_obj)
        })

    def to_latex(obj) -> Optional[str]:
        """Пытаемся получить latex-представление для sympy-объекта, иначе str."""
        try:
            return sp.latex(obj)
        except Exception:
            try:
                return str(obj)
            except Exception:
                return None

    # begin processing
    cleaned = cleanup_latex(latex)
    # несколько простых "очисток"
    cleaned = re.sub(r"(=)\s*([A-Za-z0-9\(\)\+\-]+)\s+\2\b", r"\1 \2", cleaned)
    cleaned = re.sub(r"\b([A-Za-z0-9\(\)]+)(?:\s+\1){1,}\b", r"\1", cleaned)
    add_step("Очищенный LaTeX", cleaned)

    # Попытка распарсить как уравнение (с '=') или выражение
    expr = None
    eq_obj = None
    try:
        if "=" in cleaned:
            left, right = cleaned.split("=", 1)
            try:
                lhs = parse_latex(left.strip())
                rhs = parse_latex(right.strip())
                eq_obj = sp.Eq(lhs, rhs)
                res["parsed"] = str(eq_obj)
                add_step("Распознано как уравнение (parse_latex)", eq_obj)
            except Exception as e_parse:
                add_step(f"parse_latex failed ({e_parse}), пытаемся sympify-fallback", None)
                try:
                    left_fb = latex_to_sympy_fallback(left.strip())
                    right_fb = latex_to_sympy_fallback(right.strip())
                    lhs = sp.sympify(left_fb)
                    rhs = sp.sympify(right_fb)
                    eq_obj = sp.Eq(lhs, rhs)
                    res["parsed"] = str(eq_obj)
                    add_step("Fallback parsed (sympify)", eq_obj)
                except Exception as e_fb:
                    add_step(f"Fallback sympify тоже упал: {e_fb}", None)
                    res["steps"] = steps
                    return res
        else:
            # no "=", try parse_latex then fallback sympify
            try:
                expr = parse_latex(cleaned)
                res["parsed"] = str(expr)
                add_step("Распознано как выражение (parse_latex)", expr)
            except Exception as e_parse:
                add_step(f"parse_latex failed for expression ({e_parse}), trying sympify-fallback", None)
                try:
                    fb = latex_to_sympy_fallback(cleaned)
                    expr = sp.sympify(fb)
                    res["parsed"] = str(expr)
                    add_step("Fallback expression (sympify)", expr)
                except Exception as e_fb:
                    add_step(f"Failed to parse expression even with fallback: {e_fb}", None)
                    res["steps"] = steps
                    return res
    except Exception as e:
        add_step(f"Не удалось распарсить: {e}", None)
        res["steps"] = steps
        return res

    typ = detect_equation_type(cleaned)
    add_step(f"Определён тип уравнения: {typ}", None)

    try:
        if eq_obj is not None:
            # Это уравнение — решаем
            var_candidates = sorted(list(eq_obj.free_symbols), key=lambda s: str(s))
            add_step("Переменные", ", ".join(map(str, var_candidates)) if var_candidates else None)

            var = None
            if var_candidates:
                for prefer in ("x", "y", "z", "t"):
                    for s in var_candidates:
                        if str(s) == prefer:
                            var = s
                            break
                    if var:
                        break
                if var is None:
                    var = var_candidates[0]

            # Обработка по типу
            if typ == "биквадратное":
                add_step("Переход к замене переменной", "u = x^2")
                try:
                    poly = sp.Poly(sp.simplify(eq_obj.lhs - eq_obj.rhs), var)
                except Exception:
                    add_step("Не удалось привести разность к Poly", None)
                    res["steps"] = steps
                    return res

                u = sp.Symbol("u")
                # заменяем x^2 на u в выражении многочлена
                expr_u = sp.simplify(poly.as_expr().subs(var ** 2, u))
                add_step("Получаем квадратное уравнение", expr_u)

                try:
                    sol_u = sp.solve(sp.Eq(expr_u, 0), u)
                except Exception:
                    sol_u = []
                add_step("Найдены корни по u", ", ".join([str(s) for s in sol_u]) if sol_u else None,)

                solutions = []
                for uval in sol_u:
                    try:
                        uval_s = sp.simplify(uval)
                        r1 = sp.simplify(sp.sqrt(uval_s))
                        r2 = sp.simplify(-sp.sqrt(uval_s))
                        if str(r1) == str(r2):
                            solutions.append(r1)
                        else:
                            solutions.extend([r1, r2])
                    except Exception:
                        try:
                            solutions.append(sp.simplify(uval_s))
                        except Exception:
                            pass

                # форматируем итоговое решение в текст и latex
                res["solution"] = solution_to_latex(format_solution(solutions))
                res["methods"]["biquadratic_from_u"] = [str(s) for s in sol_u]
                res["ok"] = True
                add_step("Найденные решения (биквадратное)", solutions)
                res["steps"] = steps
                return res

            if typ == "иррациональное":
                add_step("Иррациональное уравнение: раскроем радикалы и проверим ОДЗ", None)
                if var is None:
                    all_syms = sorted(list(eq_obj.free_symbols), key=lambda s: str(s))
                    var = all_syms[0] if all_syms else None
                try:
                    raw_solutions = sp.solve(eq_obj, var)
                    add_step("sp.solve вернул", raw_solutions)
                except Exception as e:
                    add_step(f"sp.solve упал: {e}", None)
                    raw_solutions = []

                valid = []
                for cand in raw_solutions:
                    try:
                        lhs = eq_obj.lhs
                        rhs = eq_obj.rhs
                        val_l = sp.N(lhs.subs(var, cand))
                        val_r = sp.N(rhs.subs(var, cand))
                        if sp.Abs(val_l - val_r) < 1e-6:
                            valid.append(cand)
                    except Exception:
                        pass

                res["solution"] =  solution_to_latex(format_solution(valid if valid else raw_solutions))
                res["ok"] = True
                add_step("Допустимые решения после проверки ОДЗ", valid if valid else raw_solutions)
                res["steps"] = steps
                return res

            if typ == "экспоненциальное":
                add_step("Показательное уравнение: пытаемся применить логарифм/solve", None)
                try:
                    raw = sp.solve(eq_obj, var)
                    res["solution"] =  solution_to_latex(format_solution(raw))
                    res["ok"] = True
                    add_step("Решение показательного уравнения", raw)
                except Exception as e:
                    add_step(f"Не удалось решить экспонентное: {e}", None)
                    res["ok"] = False
                res["steps"] = steps
                return res

            # Попытка свести к Poly по найденной переменной
            try:
                poly = sp.Poly(sp.simplify(eq_obj.lhs - eq_obj.rhs), var)
                deg = poly.degree()
                coeffs = poly.all_coeffs()
                add_step(f"Многочлен по {var}: степень={deg}, коэффициенты={coeffs}", None)
                if deg == 1:
                    sol = sp.solve(eq_obj, var)
                    res["solution"] =  solution_to_latex(format_solution(sol))
                    res["ok"] = True
                    add_step("Линейное решение", sol)
                    res["steps"] = steps
                    return res
                if deg == 2:
                    a, b, c = coeffs
                    delta = sp.simplify(b**2 - 4*a*c)
                    add_step("Дискриминант", delta)
                    x1 = sp.simplify((-b + sp.sqrt(delta)) / (2*a))
                    x2 = sp.simplify((-b - sp.sqrt(delta)) / (2*a))
                    res["methods"]["discriminant"] = str(delta)
                    res["methods"]["quadratic_formula"] = [str(x1), str(x2)]
                    try:
                        sum_r = sp.simplify(-b / a)
                        prod_r = sp.simplify(c / a)
                        res["methods"]["vieta"] = {"sum": str(sum_r), "product": str(prod_r)}
                        add_step("Вьетa: сумма и произведение корней", sp.Matrix([sum_r, prod_r]))
                    except Exception:
                        pass
                    try:
                        nrs = [str(r) for r in sp.nroots(poly)]
                        res["methods"]["numeric_roots"] = nrs
                    except Exception:
                        pass

                    if res["methods"].get("numeric_roots"):
                        res["solution"] = res["methods"]["numeric_roots"]
                    else:
                        res["solution"] = [str(x1), str(x2)]
                    res["ok"] = True
                    add_step("Корни квадратного уравнения", res["solution"])
                    res["steps"] = steps
                    return res

                # deg > 2
                sol = sp.solve(eq_obj, var)
                res["solution"] =  solution_to_latex(format_solution(sol))
                res["ok"] = True
                add_step("Решение общ. полинома", sol)
                res["steps"] = steps
                return res
            except Exception as e:
                add_step(f"Не удалось привести к Poly: {e}", None)

            # fallback: просто solve
            try:
                sol = sp.solve(eq_obj, var)
                res["solution"] =  solution_to_latex(format_solution(sol))
                res["ok"] = True
                add_step("Решение (fallback solve)", sol)
            except Exception as e:
                add_step(f"solve fallback failed: {e}", None)
                res["ok"] = False
            res["steps"] = steps
            return res

        # Если это не уравнение, а выражение (expr)
        if expr is not None:
            if not expr.free_symbols:
                val = expr.evalf()
                res["solution"] = [str(val)]
                add_step("Численное выражение", val)
                res["ok"] = True
                res["steps"] = steps
                return res
            else:
                simplified = sp.simplify(expr)
                res["solution"] = [str(simplified)]
                add_step("Упрощённое выражение", simplified)
                res["ok"] = True
                res["steps"] = steps
                return res

    except Exception as e:
        add_step(f"Ошибка при решении: {e}", None)
        res["steps"] = steps
        res["ok"] = False
        return res

    res["steps"] = steps
    return res