# utils.py — обновлённый, готовый к использованию файл
from io import BytesIO
from PIL import Image, ImageOps
import re
from typing import Tuple, Optional, List, Any
import sympy as sp

try:
    from sympy.parsing.latex import parse_latex
    _HAS_PARSE_LATEX = True
except Exception:
    _HAS_PARSE_LATEX = False

from sympy import sympify, solveset, S, simplify, Integral, Derivative
from sympy.parsing.sympy_parser import parse_expr

# Опция для отладки: установи True, чтобы видеть промежуточные строки
DEBUG = True

# Список стандартных имён функций, которые мы хотим защитить от разбиения
_FUNCTION_NAMES = [
    "sqrt", "sin", "cos", "tan", "cot", "sec", "csc",
    "log", "ln", "exp", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "Abs"
]

def preprocess_image_bytes(image_bytes: bytes, max_size=(1600,1600)) -> Image.Image:
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = ImageOps.exif_transpose(img)
    img = ImageOps.autocontrast(img)
    img.thumbnail(max_size, Image.LANCZOS)
    return img

# --------- трансформации LaTeX -> промежуточная строка ---------

def _early_latex_replacements(s: str) -> str:
    if s is None:
        return ""
    s = s.strip()
    s = s.replace("$", "")
    s = s.replace(r"\,", "")
    s = s.replace(r"\ ", "")
    # sqrt: \sqrt{...} -> sqrt(...)
    s = re.sub(r'\\sqrt\s*\{([^}]*)\}', r'sqrt(\1)', s)
    # \frac{a}{b} -> (a)/(b)
    s = re.sub(r'\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}', r'(\1)/(\2)', s)
    # \cdot -> *
    s = s.replace(r"\cdot", "*")
    return s

def _latex_simple_clean(latex: str) -> str:
    """
    Основная очистка + обработка степеней и вставка implicit multiplication.
    Вызвать _early_latex_replacements перед этой функцией.
    """
    if latex is None:
        return ""
    s = latex
    # заменяем ^{...} и ^x на **(...)
    s = re.sub(r'\^\{([^}]*)\}', r'**(\1)', s)
    s = s.replace("^", "**")
    # убрать лишние \quad и т.п.
    s = re.sub(r'\\(quad|qquad|,|;)', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()

    # вставим implicit multiplication, но сначала защитим имена функций
    s = _insert_implicit_multiplication(s)
    return s

# --------- защита имён функций и implicit multiplication ---------

def _protect_function_names(s: str) -> Tuple[str, dict]:
    mapping = {}
    for name in _FUNCTION_NAMES:
        # заменим только те вхождения, где имя функции идёт целиком (границы)
        pattern = rf'(?<![A-Za-z0-9_]){name}(?=\s*\(|\s*\{{|\s+[A-Za-z0-9])'
        def repl(m, n=name):
            token = f"__FUNC_{n.upper()}__"
            mapping[token] = n
            return token
        s = re.sub(pattern, repl, s)
    return s, mapping

def _restore_function_names(s: str, mapping: dict) -> str:
    for token, name in mapping.items():
        s = s.replace(token, name)
    return s

def _insert_implicit_multiplication(s: str) -> str:
    """
    Вставляем '*' в типичных местах implicit multiplication (3x, x y, )x, x( ), но
    не разрезаем защищённые имена функций.
    """
    if not s:
        return s
    s_prot, mapping = _protect_function_names(s)

    # 1) digit followed by letter or '(' : 3x -> 3*x, 3(x) -> 3*(x)
    s_prot = re.sub(r'(?<=\d)(?=[A-Za-z\(])', '*', s_prot)
    # 2) letter or ) or digit followed by letter or ( : x y -> x*y, )x -> )*x, x( -> x*(
    s_prot = re.sub(r'(?<=[A-Za-z0-9\)])(?=[A-Za-z\(])', '*', s_prot)
    # 3) spaces between tokens -> '*' (если между идентификаторами/числами/скобками)
    s_prot = re.sub(r'(?<=[A-Za-z0-9\)])\s+(?=[A-Za-z0-9\(])', '*', s_prot)

    s_final = _restore_function_names(s_prot, mapping)
    return s_final

# --------- интегралы и производные (специальные обработки) ---------

def _handle_integral_pattern(latex: str) -> Optional[str]:
    s = latex.strip()
    pattern = r'\\int(?:_\{?([^}\^\s]*)\}?|\s*_\s*([^{}\s^]))?(?:\^\{?([^}\s]*)\}?|\s*\^\s*([^{}\s]))?\s*(.*?)\s*d([A-Za-z])'
    m = re.search(pattern, s, flags=re.DOTALL)
    if m:
        lower = m.group(1) or m.group(2)
        upper = m.group(3) or m.group(4)
        integrand = m.group(5) or ""
        var = m.group(6)
        integrand = integrand.strip()
        # применим ранние и простые очистки к интегранту
        integrand = _early_latex_replacements(integrand)
        integrand = _latex_simple_clean(integrand)
        if lower and upper:
            return f"Integral({integrand}, ({var}, {lower}, {upper}))"
        else:
            return f"Integral({integrand}, {var})"
    return None

def _handle_derivative_pattern(latex: str) -> Optional[str]:
    s = latex.strip()
    # \frac{d}{dx} expr
    m = re.match(r'\\frac\{d\}\{d([A-Za-z])\}\s*(.+)', s)
    if m:
        var = m.group(1)
        expr = m.group(2)
        expr = _early_latex_replacements(expr)
        expr = _latex_simple_clean(expr)
        return f"Derivative({expr}, {var})"
    # d/dx expr
    m2 = re.match(r'd\/d([A-Za-z])\s*(.+)', s)
    if m2:
        var = m2.group(1)
        expr = m2.group(2)
        expr = _early_latex_replacements(expr)
        expr = _latex_simple_clean(expr)
        return f"Derivative({expr}, {var})"
    return None

# --------- локальные функции/константы для sympy парсинга ---------

def _sympy_fn_locals():
    funcs = ["sqrt","sin","cos","tan","cot","sec","csc",
             "asin","acos","atan","sinh","cosh","tanh",
             "log","ln","exp","Abs"]
    local = {}
    for name in funcs:
        if hasattr(sp, name):
            local[name] = getattr(sp, name)
    local.update({"pi": sp.pi, "E": sp.E})
    return local

# --------- главный парсер LaTeX -> SymPy ---------

def latex_to_sympy(latex: str) -> Optional[Any]:
    if not latex:
        return None

    if DEBUG:
        print("raw latex:", repr(latex))

    # 1) Если parse_latex доступен, пробуем его
    if _HAS_PARSE_LATEX:
        try:
            expr = parse_latex(latex)
            if DEBUG:
                print("parse_latex succeeded ->", expr)
            return expr
        except Exception as e:
            if DEBUG:
                print("parse_latex failed:", e)
            pass

    # 2) Специальная обработка интегралов/производных
    integ = _handle_integral_pattern(latex)
    if integ:
        if DEBUG:
            print("integral pattern ->", integ)
        try:
            return parse_expr(integ, evaluate=True, local_dict=_sympy_fn_locals())
        except Exception:
            try:
                return sympify(integ, locals=_sympy_fn_locals())
            except Exception:
                return None

    deriv = _handle_derivative_pattern(latex)
    if deriv:
        if DEBUG:
            print("derivative pattern ->", deriv)
        try:
            return parse_expr(deriv, evaluate=True, local_dict=_sympy_fn_locals())
        except Exception:
            try:
                return sympify(deriv, locals=_sympy_fn_locals())
            except Exception:
                return None

    # 3) ранние замены (sqrt, frac и т.д.)
    s = _early_latex_replacements(latex)
    if DEBUG:
        print("after early replacements:", s)

    # 4) основная очистка (включает implicit multiplication)
    s = _latex_simple_clean(s)
    if DEBUG:
        print("after simple clean:", s)

    # 5) если есть '=', приводим к (left)-(right)
    if "=" in s:
        left, right = s.split("=", 1)
        expr_str = f"({left})-({right})"
    else:
        expr_str = s

    if DEBUG:
        print("expr_str to parse:", expr_str)

    # 6) попытки парсинга: sympify -> parse_expr(with locals) -> parse_expr
    try:
        expr = sympify(expr_str, locals=_sympy_fn_locals())
        if DEBUG:
            print("sympify succeeded ->", expr)
        return expr
    except Exception as e:
        if DEBUG:
            print("sympify failed:", e)

    try:
        expr = parse_expr(expr_str, evaluate=True, local_dict=_sympy_fn_locals())
        if DEBUG:
            print("parse_expr with locals succeeded ->", expr)
        return expr
    except Exception as e:
        if DEBUG:
            print("parse_expr with locals failed:", e)

    try:
        expr = parse_expr(expr_str, evaluate=True)
        if DEBUG:
            print("parse_expr fallback succeeded ->", expr)
        return expr
    except Exception as e:
        if DEBUG:
            print("final parse failed:", e)
        return None

# --------- решение выражений/уравнений через sympy ---------

def solve_math_from_sympy(expr) -> Tuple[List[str], List[str]]:
    steps = []
    if expr is None:
        return [], ["No expression parsed"]

    # Integral / Derivative
    try:
        if expr.func == Integral:
            steps.append("Detected integral expression")
            res = expr.doit()
            steps.append(f"Integrated: {res}")
            return [str(res)], steps
        if expr.func == Derivative:
            steps.append("Detected derivative expression")
            res = expr.doit()
            steps.append(f"Derivative: {res}")
            return [str(res)], steps
    except Exception:
        pass

    free = list(expr.free_symbols)
    if len(free) == 0:
        try:
            val = expr.evalf()
            steps.append(f"Numeric evaluation: {val}")
            return [str(val)], steps
        except Exception:
            try:
                s = simplify(expr)
                steps.append(f"Simplified: {s}")
                return [str(s)], steps
            except Exception as e:
                steps.append(f"Evaluation/Simplify failed: {e}")
                return [], steps
    else:
        x = free[0]
        steps.append(f"Solving for variable: {x}")
        try:
            sol = solveset(expr, x, domain=S.Complexes)
            sol_list = [str(s) for s in sol]
            steps.append(f"Solutions: {sol_list}")
            return sol_list, steps
        except Exception as e:
            try:
                from sympy import solve
                sol2 = solve(expr, x)
                sol2_list = [str(s) for s in sol2]
                steps.append(f"solve() returned: {sol2_list}")
                return sol2_list, steps
            except Exception as e2:
                steps.append(f"Solving failed: {e}; fallback failed: {e2}")
                return [], steps

def solve_math_from_latex(latex: str) -> dict:
    parsed_expr = latex_to_sympy(latex)
    if parsed_expr is None:
        return {"ok": False, "parsed": None, "solution": [], "steps": ["Failed to parse LaTeX to expression."]}
    solutions, steps = solve_math_from_sympy(parsed_expr)
    return {
        "ok": True,
        "latex": latex,
        "parsed": str(parsed_expr),
        "solution": solutions,
        "steps": steps
    }
