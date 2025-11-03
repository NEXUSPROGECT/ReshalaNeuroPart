from io import BytesIO
from typing import Tuple, Optional, List, Any, Dict
import re
from PIL import Image, ImageOps

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr
from sympy import sympify, solveset, S, simplify, Integral, Derivative, integrate
from sympy.core.relational import Relational

# try to use parse_latex if environment has working antlr / latex2sympy or sympy.parse_latex
try:
    from sympy.parsing.latex import parse_latex  # preferred (sympy>=1.12)
    _HAS_PARSE_LATEX = True
except Exception:
    _HAS_PARSE_LATEX = False

# DEBUG toggle
DEBUG = False

# ---------- image preprocessing ----------
def preprocess_image_bytes(image_bytes: bytes, max_size: Tuple[int,int]=(1600,1600)) -> Image.Image:
    """
    Базовая предобработка изображения перед передачей в pix2tex:
    - поворот по EXIF
    - автоконтраст
    - thumbnail (ограничение размера)
    """
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = ImageOps.exif_transpose(img)
    img = ImageOps.autocontrast(img)
    img.thumbnail(max_size, Image.LANCZOS)
    return img

# ---------- simple early replacements (frac, sqrt, etc.) ----------
def _early_latex_replacements(s: str) -> str:
    """
    Ранние простые замены, которые удобны до основной санитации.
    Не пытается разбивать на символы — только очевидные подстановки.
    """
    if not s:
        return s
    s = s.strip()
    s = s.replace("$", "")
    s = s.replace(r"\,", "")
    s = s.replace(r"\ ", "")
    # оставляем \frac и \sqrt как есть (они нужны parse_latex или _latex_simple_clean обработает)
    # но уже заменим некритичные перечисленные
    s = s.replace(r"\cdot", "*")
    s = s.replace(r"\times", "*")
    return s

# ---------- sanitize and normalize LaTeX commands ----------
# Allowed higher-level commands to keep (we still process them)
_ALLOWED_COMMANDS = {'frac', 'sqrt', 'int'}
# Commands to remove or convert their braces content to plain content
_REMOVE_COMMANDS_SIMPLE = (
    'mathrm', 'text', 'mathbf', 'mathit', 'mathcal', 'textstyle', 'bigvee', 'underline'
)

_re_command_with_braces = re.compile(r'\\([A-Za-z]+)\s*\{([^}]*)\}')
_re_command_no_brace = re.compile(r'\\([A-Za-z]+)(?![A-Za-z0-9])')

_GREEK = {
    r'\alpha': 'alpha', r'\beta': 'beta', r'\gamma': 'gamma', r'\delta': 'delta',
    r'\Delta': 'Delta', r'\chi': 'chi', r'\rho': 'rho', r'\mu': 'mu', r'\nu': 'nu',
    r'\sigma': 'sigma', r'\pi': 'pi', r'\theta': 'theta', r'\phi': 'phi'
}


# ---------- AGGRESSIVE CLEANUP: добавьте в utils.py ----------

# список команд, которые мы никогда не хотим оставлять (форматирование / стрелки / логические символы и т.д.)
_AGGRESSIVE_REMOVE_TOKENS = [
    r'\\backslash', r'\\stackrel', r'\\longrightarrow', r'\\rightarrow', r'\\leftarrow',
    r'\\leftrightarrow', r'\\bigvee', r'\\mathcal', r'\\mathsf', r'\\textstyle',
    r'\\mp', r'\\mid', r'\\o', r'\\O', r'\\slash', r'\\slash_', r'\\cal', r'\\mathrm',
    r'\\text', r'\\underline', r'\\over', r'\\cdots', r'\\dots'
]

# шаблон: любой \command{...} или \command^... или \command_sub ... (безопасно удалить, если не в ALLOWED)
_re_cmd_with_opt = re.compile(r'\\[A-Za-z]+\s*(?:\{[^}]*\}|\^\{[^}]*\}|\_\{[^}]*\}|\^[A-Za-z0-9]|_[A-Za-z0-9])?')

def _aggressive_cleanup(s: str) -> str:
    """
    Жёстко удаляет не-математические команды и остатки шумовых токенов.
    - удаляет все \command{...}/\command^x/\command_x, кроме разрешенных (\frac, \sqrt, \int)
    - удаляет конкретные known-noise tokens (stackrel, longrightarrow и т.д.)
    - чистит одиночные неалфавитные хвосты
    """
    if not s:
        return s

    # 1) удаляем известные шумовые токены целиком
    for pat in _AGGRESSIVE_REMOVE_TOKENS:
        s = re.sub(pat, '', s)

    # 2) удаляем все \command{...} и \command^... и \command_..., но сохраняем разрешённые
    # временно защитим разрешённые команды
    ALLOWED = {'\\frac', '\\sqrt', '\\int'}
    # заменяем разрешённые на токены
    token_map = {}
    for i, a in enumerate(ALLOWED):
        token = f"__ALW_{i}__"
        token_map[token] = a
        s = s.replace(a, token)

    # удаляем остальные \commands (совместно с опциональным аргументом)
    s = _re_cmd_with_opt.sub('', s)

    # восстановим разрешённые токены обратно
    for token, orig in token_map.items():
        s = s.replace(token, orig)

    # 3) убираем повторяющиеся спецсимволы и одиночные неполезные символы
    s = re.sub(r'[^\x00-\x7F]+', ' ', s)  # non-ascii -> space (опционально)
    s = re.sub(r'[\[\]\{\}]', ' ', s)     # скобки -> пробелы (мы позже переводим {}->())
    s = re.sub(r'\s+', ' ', s).strip()

    # 4) удаляем «висящие» подчёрки/строки вида backslash_ и т.п.
    s = re.sub(r'\\[A-Za-z0-9]+_', '', s)
    s = re.sub(r'_[^A-Za-z0-9\{\(]+', '', s)

    # 5) финальная чистка мелких артефактов: 'mathrm'/'text' без обратного слеша
    s = re.sub(r'\b(?:mathrm|text|mathsf|mathcal|cal|mathbf)\b', '', s)

    s = re.sub(r'\s+', ' ', s).strip()
    return s

# ---------- улучшение выбора переменной: фильтруем мусорные имена ----------
def _filter_symbol_list(symbols_list: List[Any]) -> List[Any]:
    """Отфильтровать явно некорректные/шумовые символы ('mathrm','backslash', и т.д.)"""
    bad_names = {'mathrm', 'text', 'backslash', 'slash', 'sb', 'sp', 'mp', 'mid', 'textstyle', 'bigvee_'}
    filtered = [s for s in symbols_list if str(s) not in bad_names and re.match(r'^[A-Za-z][A-Za-z0-9_]*$', str(s))]
    # если ничего не осталось — вернём оригинал (позволим sympy выбирать)
    return filtered if filtered else symbols_list

def _sanitize_latex_commands(latex: str) -> str:
    """
    Преобразует LaTeX, удаляет/заменяет форматирующие команды, переводит греческие буквы.
    Цель — оставить математическую семантику, пригодную для дальнейшего парсинга.
    """
    if not latex:
        return latex
    s = latex

    # 1) обработка команд вида \cmd{...}
    def repl_cmd_with_braces(m):
        cmd = m.group(1)
        content = m.group(2)
        if cmd in _ALLOWED_COMMANDS:
            # сохраняем команду — дальнейшие функции разберут
            return f"\\{cmd}{{{content}}}"
        if cmd in _REMOVE_COMMANDS_SIMPLE:
            inner = content.strip()
            # если inner — сочетание из букв без пробела (например "bx"), вставим implied multiplication b*x
            if re.fullmatch(r'[A-Za-z]{2,}', inner):
                inner = re.sub(r'(?<=([A-Za-z]))(?=([A-Za-z]))', '*', inner)  # "bx" -> "b*x"
            return inner
        if cmd == 'sb':
            return "_{" + content + "}"
        if cmd == 'sp':
            return "^{" + content + "}"
        # по умолчанию оставим содержимое (удаляем саму команду)
        return content

    s = _re_command_with_braces.sub(repl_cmd_with_braces, s)

    # 2) replace known greek commands
    for k, v in _GREEK.items():
        s = s.replace(k, v)

    # 3) replace \left / \right and some tokens
    s = s.replace(r'\left', '').replace(r'\right', '')

    # 4) replace \times and \cdot (double-check)
    s = s.replace(r'\times', '*').replace(r'\cdot', '*')

    # 5) remove other simple commands without braces, keep a few allowed ones
    def repl_cmd_no_brace(m):
        cmd = m.group(1)
        if cmd in _ALLOWED_COMMANDS:
            return "\\" + cmd
        if cmd in _REMOVE_COMMANDS_SIMPLE:
            return ""
        # unknown -> remove
        return ''
    s = _re_command_no_brace.sub(repl_cmd_no_brace, s)

    # 6) normalize braces to parentheses (makes parse_expr simpler after replacements)
    s = s.replace('{', '(').replace('}', ')')

    # 7) tidy spaces
    s = re.sub(r'\s+', ' ', s).strip()
    return s

# ---------- garbage detection ----------
def _is_garbage_latex(s: str, threshold: float = 0.6) -> bool:
    """
    Возвращает True, если строка содержит слишком много непонятных символов (форматирование),
    т.е. не похоже на простое алгебраическое выражение.
    threshold — доля допустимых символов (буквы, цифры и баз. операторы).
    """
    if not s:
        return True
    total = len(s)
    # допустимые символы: латинские, цифры, базовые матиматические символы и пробел
    allowed_re = re.compile(r'[A-Za-z0-9\+\-\*/\^\_\=\(\)\[\]\.,\s\*]+')
    allowed_parts = re.findall(allowed_re, s)
    allowed_count = sum(len(p) for p in allowed_parts)
    frac = allowed_count / total
    if DEBUG:
        print("garbage check:", frac, "allowed/total:", allowed_count, total)
    return frac < threshold

# ---------- fix dangling operators ----------
def _fix_dangling_operators(s: str) -> str:
    """
    Убирает одиночные '*' или другие операторы рядом с '=' или в начале/конце строки.
    """
    if not s:
        return s
    # звездочка непосредственно перед/после '='
    s = re.sub(r'\*\s*(?==)', '', s)
    s = re.sub(r'(?<=\=)\s*\*', '', s)
    # убрать подряд идущие операторы типа '+*' -> '+'
    s = re.sub(r'(?<=[\+\-*/])\s*[\+\-*/]\s*', '', s)
    # ведущие/замыкающие операторы
    s = re.sub(r'^[\+\-*/\s]+', '', s)
    s = re.sub(r'[\+\-*/\s]+$', '', s)
    # сократить повторяющиеся '*' (если появились)
    s = re.sub(r'\*{2,}', '*', s)
    return s

# ---------- implicit multiplication & protecting function names ----------
_FUNCTION_NAMES = [
    "sqrt", "sin", "cos", "tan", "cot", "sec", "csc",
    "log", "ln", "exp", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "Abs"
]

def _protect_function_names(s: str) -> Tuple[str, Dict[str,str]]:
    mapping: Dict[str,str] = {}
    for name in _FUNCTION_NAMES:
        # Находим имя функции перед '(' или '{' или пробелом и защищаем токеном
        pattern = rf'(?<![A-Za-z0-9_]){name}(?=\s*\(|\s*\(|\s*\{{|\s+[A-Za-z0-9])'
        # заменяем на токен
        token = f"__FUNC_{name.upper()}__"
        s_new, n = re.subn(pattern, token, s)
        if n:
            mapping[token] = name
            s = s_new
    return s, mapping

def _restore_function_names(s: str, mapping: Dict[str,str]) -> str:
    for token, name in mapping.items():
        s = s.replace(token, name)
    return s

def _insert_implicit_multiplication(s: str) -> str:
    """
    Вставляет '*' там, где подразумевается умножение, но не ломает защищённые имена функций.
    """
    if not s:
        return s
    s_prot, mapping = _protect_function_names(s)
    # 1) digit followed by letter or '('
    s_prot = re.sub(r'(?<=\d)(?=[A-Za-z\(])', '*', s_prot)
    # 2) letter or ) or digit followed by letter or ( : x y -> x*y, )x -> )*x, x( -> x*(
    s_prot = re.sub(r'(?<=[A-Za-z0-9\)])(?=[A-Za-z\(])', '*', s_prot)
    # 3) replace spaces between identifier/number/closing paren and next id/number/paren with '*'
    s_prot = re.sub(r'(?<=[A-Za-z0-9\)])\s+(?=[A-Za-z0-9\(])', '*', s_prot)
    s_final = _restore_function_names(s_prot, mapping)
    return s_final

# ---------- special handling: integrals and derivatives ----------
def _handle_integral_pattern(latex: str) -> Optional[str]:
    """
    Попытаться распознать базовые формы интеграла:
    \int_a^b expr dx, \int_{a}^{b} expr dx, \int expr dx (неопределённый)
    Возвращает строку вида Integral(expr, (x,a,b)) или None
    """
    if not latex:
        return None
    s = latex.strip()
    pattern = r'\\int(?:_\{?([^}\^\s]*)\}?|\s*_\s*([^{}\s^]))?(?:\^\{?([^}\s]*)\}?|\s*\^\s*([^{}\s]))?\s*(.*?)\s*d([A-Za-z])'
    m = re.search(pattern, s, flags=re.DOTALL)
    if m:
        lower = m.group(1) or m.group(2)
        upper = m.group(3) or m.group(4)
        integrand = m.group(5) or ""
        var = m.group(6)
        integrand = integrand.strip()
        integrand = _early_latex_replacements(integrand)
        integrand = _sanitize_latex_commands(integrand)
        integrand = _fix_dangling_operators(integrand)
        integrand = _insert_implicit_multiplication(integrand)
        if lower and upper:
            return f"Integral({integrand}, ({var}, {lower}, {upper}))"
        else:
            return f"Integral({integrand}, {var})"
    return None

def _handle_derivative_pattern(latex: str) -> Optional[str]:
    """
    Простая обработка шаблонов вида \frac{d}{dx} expr  и d/dx expr
    """
    if not latex:
        return None
    s = latex.strip()
    m = re.match(r'\\frac\{d\}\{d([A-Za-z])\}\s*(.+)', s)
    if m:
        var = m.group(1)
        expr = m.group(2)
        expr = _early_latex_replacements(expr)
        expr = _sanitize_latex_commands(expr)
        expr = _fix_dangling_operators(expr)
        expr = _insert_implicit_multiplication(expr)
        return f"Derivative({expr}, {var})"
    m2 = re.match(r'd\/d([A-Za-z])\s*(.+)', s)
    if m2:
        var = m2.group(1)
        expr = m2.group(2)
        expr = _early_latex_replacements(expr)
        expr = _sanitize_latex_commands(expr)
        expr = _fix_dangling_operators(expr)
        expr = _insert_implicit_multiplication(expr)
        return f"Derivative({expr}, {var})"
    return None

# ---------- detect "complex" constructs that likely aren't simple algebra ----------
_COMPLEX_TOKENS = [
    r'\\sum\b', r'\\prod\b', r'\\partial\b', r'\\nabla\b',
    r'\\backslash\b', r'\\mathrm\b', r'\\left\b', r'\\right\b',
    r'\\begin\b', r'\\matrix\b', r'\\over\b', r'\\substack\b'
]

def _contains_complex_constructs(latex: str) -> bool:
    if not latex:
        return False
    for p in _COMPLEX_TOKENS:
        if re.search(p, latex):
            return True
    return False

# ---------- try to extract a simple algebraic equation from complex LaTeX ----------
def _replace_greek_and_simple_cmds(s: str) -> str:
    if not s:
        return s
    s = _sanitize_latex_commands(s)
    # additional replacements already done in sanitize, repeat safety:
    for k,v in _GREEK.items():
        s = s.replace(k, v)
    # tidy
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def _try_extract_simple_equation(latex: str) -> Optional[str]:
    """
    Извлекает подстроку вида '... = ...' с допустимыми символами.
    Возвращает самую длинную подходящую подстроку или None.
    """
    if not latex:
        return None
    s = _replace_greek_and_simple_cmds(latex)
    # попытка найти кандидатов содержащих '='
    # Разрешаем латинские, цифры, операторы, скобки, точки, запятые и пробелы
    candidates = re.findall(r'([A-Za-z0-9\(\)\[\]\+\-\*/\^\.\s=,_\*]+=[A-Za-z0-9\(\)\[\]\+\-\*/\^\.\s,_\*]+)', s)
    if not candidates:
        return None
    candidate = max(candidates, key=len).strip()
    candidate = re.sub(r'\s+', ' ', candidate)
    if re.search(r'[A-Za-z0-9]', candidate):
        return candidate
    return None

# ---------- local sympy function mapping for parse_expr ----------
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

# ---------- selection of variable to solve for ----------
def choose_solve_variable(expr) -> Optional[sp.Symbol]:
    """
    Умный выбор переменной для решения.
    - Если Eq: берём символы из lhs U rhs
    - Предпочтительные имена: x, y, z, a, b, c, chi
    """
    free = []
    try:
        if isinstance(expr, Relational):
            free = list(expr.lhs.free_symbols.union(expr.rhs.free_symbols))
        else:
            free = list(expr.free_symbols)
    except Exception:
        try:
            free = list(expr.free_symbols)
        except Exception:
            free = []
    free = _filter_symbol_list(free)
    pref = ['x','y','z','a','b','c','chi']
    for p in pref:
        for s in free:
            if str(s) == p:
                return s
    return free[0] if free else None

# ---------- main latex -> sympy parser ----------
def latex_to_sympy(latex: str) -> Optional[Any]:
    """
    Главная конвертация LaTeX -> SymPy expression.
    Возвращает SymPy expression или None.
    Последовательность:
      - пробуем parse_latex (если доступен)
      - если есть сложные токены и parse_latex не справился — пытаемся извлечь простую алгебру
      - иначе санитизируем строку, вставляем implicit *, приводим '=' к expr==0 и парсим
    """
    if not latex:
        return None
    if DEBUG:
        print("raw latex:", repr(latex))

    # 0. direct parse_latex attempt
    if _HAS_PARSE_LATEX:
        try:
            expr = parse_latex(latex)
            if DEBUG:
                print("parse_latex succeeded ->", expr)
            return expr
        except Exception as e:
            if DEBUG:
                print("parse_latex failed:", e)

    # 1. if it contains complex constructs -> try to extract simple algebraic piece
    if _contains_complex_constructs(latex):
        if DEBUG:
            print("Detected complex constructs in LaTeX")
        simple = _try_extract_simple_equation(latex)
        if simple:
            if DEBUG:
                print("Extracted simple candidate:", simple)
            s = _early_latex_replacements(simple)
            s = _sanitize_latex_commands(s)
            s = _fix_dangling_operators(s)
            s = _insert_implicit_multiplication(s)
            if "=" in s:
                left, right = s.split("=", 1)
                expr_str = f"({left})-({right})"
            else:
                expr_str = s
            if DEBUG:
                print("expr_str from extracted candidate:", expr_str)
            try:
                return parse_expr(expr_str, evaluate=True, local_dict=_sympy_fn_locals())
            except Exception as ex:
                if DEBUG:
                    print("parse_expr failed for extracted candidate:", ex)
                try:
                    return sympify(expr_str, locals=_sympy_fn_locals())
                except Exception:
                    return None
        else:
            # не получилось извлечь простую алгебру — прекращаем и возвращаем None
            if DEBUG:
                print("Could not extract simple algebraic candidate from complex LaTeX.")
            return None

    # 2. обычный путь: sanitize -> clean -> implicit mult -> parse
    s = _early_latex_replacements(latex)
    s = _sanitize_latex_commands(s)
    s = _fix_dangling_operators(s)
    s = _aggressive_cleanup(s)

    # detect garbage after sanitization
    if _is_garbage_latex(s):
        if DEBUG:
            print("garbage after aggressive cleanup:", s)
        return None

    s = _insert_implicit_multiplication(s)
    # power handling: ^{...} -> **(...) done below if needed by parse_expr

    # convert caret to python power if any leftover
    s = re.sub(r'\^\{([^}]*)\}', r'**(\1)', s)
    s = s.replace('^', '**')

    # if contains '=' -> transform to left-right
    if "=" in s:
        left, right = s.split("=", 1)
        expr_str = f"({left})-({right})"
    else:
        expr_str = s

    if DEBUG:
        print("expr_str to parse:", expr_str)

    # try sympify / parse_expr with locals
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

# ---------- solve expression / equation ----------
def solve_math_from_sympy(expr) -> Tuple[List[str], List[str]]:
    """
    Решение симпового выражения:
    - если Integral/Derivative — делаем .doit()
    - если нет свободных символов — numeric eval / simplify
    - если есть свободные символы — считаем уравнение expr==0 и решаем для выбранной переменной
    Возвращает (solutions, steps)
    """
    steps: List[str] = []
    if expr is None:
        return [], ["No expression parsed"]

    # handle Eq (Relational) by converting to expr = lhs - rhs
    if isinstance(expr, Relational):
        lhs = expr.lhs
        rhs = expr.rhs
        if DEBUG:
            print("Detected relational Eq:", expr)
        expr = lhs - rhs  # treat it as expr == 0

    # Integral / Derivative
    try:
        if isinstance(expr, Integral) or getattr(expr, 'func', None) is Integral:
            steps.append("Detected integral expression")
            res = expr.doit()
            steps.append(f"Integrated: {res}")
            return [str(res)], steps
        if isinstance(expr, Derivative) or getattr(expr, 'func', None) is Derivative:
            steps.append("Detected derivative expression")
            res = expr.doit()
            steps.append(f"Derivative: {res}")
            return [str(res)], steps
    except Exception as e:
        if DEBUG:
            print("Integral/Derivative .doit failed:", e)

    free = list(expr.free_symbols)
    if len(free) == 0:
        # numeric evaluation or simplify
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
        var = choose_solve_variable(expr)
        steps.append(f"Solving for variable: {var}")
        try:
            sol = solveset(expr, var, domain=S.Complexes)
            sol_list = [str(s) for s in sol]
            steps.append(f"Solutions: {sol_list}")
            return sol_list, steps
        except Exception as e:
            # fallback to solve
            try:
                sol2 = sp.solve(expr, var)
                sol2_list = [str(s) for s in sol2]
                steps.append(f"solve() returned: {sol2_list}")
                return sol2_list, steps
            except Exception as e2:
                steps.append(f"Solving failed: {e}; fallback failed: {e2}")
                return [], steps

def solve_math_from_latex(latex: str) -> dict:
    """
    Финальная оболочка: принимает latex (строку), возвращает словарь:
    { ok: bool, latex: raw, parsed: str or None, solution: [], steps: [] }
    """
    parsed_expr = latex_to_sympy(latex)
    if parsed_expr is None:
        return {
            "ok": False,
            "latex": latex,
            "parsed": None,
            "solution": [],
            "steps": ["Failed to parse LaTeX to expression. Possibly unsupported or garbage output from OCR."]
        }
    solutions, steps = solve_math_from_sympy(parsed_expr)
    return {
        "ok": True,
        "latex": latex,
        "parsed": str(parsed_expr),
        "solution": solutions,
        "steps": steps
    }

# ---------- quick test block ----------
if __name__ == "__main__":
    DEBUG = True
    examples = [
        r"x^2 + 3x = 0",
        r"\frac{1}{2} x^2 + 3x = 0",
        r"\sqrt{4}",
        r"\int_0^1 x^2 dx",
        r"\frac{d}{dx} x^2",
        # dirty/physics-like example
        r"S=\int_{x}\left\{\frac{1}{2}\sum_{a}\partial^{\mu}\chi_{a}\partial_{\mu}\chi_{a}+V(\rho)\right\}",
        # some OCR-mess examples
        r"5-6\times= -5\times+1",
        r"\Delta\chi^{2}+\mathrm{bx}+\mathrm{G}=0",
        r"3x + 1 = 2x + 7",
    ]
    for ex in examples:
        print("=== example ===", ex)
        res = solve_math_from_latex(ex)
        print(res)