from io import BytesIO
from PIL import Image, ImageOps
import re
from sympy import sympify, solveset, S
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)

def preprocess_image_bytes(image_bytes):
    """
    Возвращает PIL Image, базовая предобработка: grayscale, автоконтраст, resize (если нужно).
    Для реальной задачи стоит делать crop, deskew, binarization, поиск bbox'ов формул и т.д.
    """
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    # Небольшая предобработка:
    img = ImageOps.exif_transpose(img)  # учитывать ориентацию
    img = ImageOps.autocontrast(img)
    # Можно уменьшить или увеличить:
    max_size = (1600, 1600)
    img.thumbnail(max_size, Image.LANCZOS)
    return img

def latex_to_sympy(latex: str):
    """
    Улучшенная эвристика преобразования LaTeX->строка для sympy.parse_expr.
    Делает:
    - простые замены \frac -> (a)/(b)
    - ^ -> **
    - удаляет $ и лишние escape-символы
    - добавляет явный '*' в некоторых случаях (число+переменная, )+переменная, переменная+переменная)
    Возвращает строку, пригодную для parse_expr, или None.
    """
    if not latex:
        return None

    s = latex.strip()

    # убрать $ и лишние символы
    s = s.replace("$", "")
    s = s.replace(r"\,", "")
    s = s.replace(r"\ ", "")
    s = s.replace(r"\;", "")
    s = s.replace(r"\!", "")

    # обрабатывать \frac{a}{b} -> (a)/(b)
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", s)

    # заменить common LaTeX commands, например \cdot -> *
    s = s.replace(r"\cdot", "*")

    # степени: ^ -> **
    s = s.replace("^", "**")

    # убрать окружения \left \right (простая эвристика)
    s = s.replace(r"\left", "")
    s = s.replace(r"\right", "")

    # удалить двойные пробелы
    s = re.sub(r"\s+", " ", s).strip()

    # Добавить * между цифрой и буквой, между ) и буквой/цифрой, между буквой и цифрой/буквой если нужно.
    # Примеры: "3x" -> "3*x", ")x" -> ")*x", "x(" -> "x*("
    s = re.sub(r"(?<=\d)(?=[A-Za-z\(])", "*", s)   # число перед буквой или '('
    s = re.sub(r"(?<=\))(?=[A-Za-z0-9\(])", "*", s) # ')' перед буквой/цифрой/'('
    s = re.sub(r"(?<=[A-Za-z])(?=[A-Za-z0-9\(])", "*", s) # буква перед буквой/цифрой/'('

    # Если есть '=', приводим уравнение к выражению == 0: (L) - (R)
    if "=" in s:
        left, right = s.split("=", 1)
        expr = f"({left})-({right})"
        # чистим пробелы
        expr = re.sub(r"\s+", " ", expr).strip()
        return expr
    else:
        return s

def solve_expression(expr_str: str):
    """
    Попытка решить выражение/уравнение с помощью SymPy с поддержкой неявного умножения.
    Возвращает (solution_list_or_value, steps_list).
    Бросает RuntimeError при ошибке парсинга/решения.
    """
    steps = []
    if not expr_str:
        raise RuntimeError("empty expression")

    # преобразования для parse_expr (включаем implicit_multiplication_application)
    transformations = standard_transformations + (implicit_multiplication_application,)

    try:
        expr = parse_expr(expr_str, transformations=transformations, evaluate=True)
    except Exception as e:
        raise RuntimeError(f"parse error: {e}")

    steps.append(f"Parsed expression: {expr}")

    free = list(expr.free_symbols)
    if len(free) == 0:
        # числовое выражение
        try:
            val = expr.evalf()
            steps.append(f"Numeric evaluation: {val}")
            return [str(val)], steps
        except Exception as e:
            raise RuntimeError(f"evaluation error: {e}")
    else:
        # решаем уравнение expr == 0 по первой переменной
        x = free[0]
        try:
            sol = solveset(expr, x, domain=S.Complexes)
            sol_list = [str(s) for s in sol]
            steps.append(f"Solved for {x}: {sol_list}")
            return sol_list, steps
        except Exception as e:
            raise RuntimeError(f"solve error: {e}")