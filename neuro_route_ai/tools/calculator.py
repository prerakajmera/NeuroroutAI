import ast
import operator
import re
import math
from typing import Optional

from sympy import (
    parse_expr,
    simplify,
    solve,
    diff,
    integrate,
    symbols,
    Symbol,
    SympifyError,
)
from sympy.parsing.sympy_parser import (
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)


class Calculator:
    TRANSFORMATIONS = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
    )

    SAFE_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
        ast.Mod: operator.mod,
    }

    SAFE_FUNCTIONS = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "pow": pow,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "sinh": math.sinh,
        "cosh": math.cosh,
        "tanh": math.tanh,
        "log": math.log,
        "ln": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "exp": math.exp,
        "ceil": math.ceil,
        "floor": math.floor,
        "factorial": math.factorial,
    }

    SAFE_CONSTANTS = {
        "pi": math.pi,
        "e": math.e,
        "E": math.e,
        "oo": math.inf,
    }

    def _validate_math_ast(self, expr_str: str) -> None:
        if "__" in expr_str:
            raise ValueError("Unsafe identifier in expression")
        prepared = expr_str.replace("^", "**")
        prepared = re.sub(r"(\d)([a-zA-Z\(])", r"\1*\2", prepared)
        prepared = re.sub(r"(\))(\d|[a-zA-Z\(])", r"\1*\2", prepared)
        tree = ast.parse(prepared, mode="eval")
        for node in ast.walk(tree):
            if isinstance(
                node,
                (
                    ast.Expression,
                    ast.BinOp,
                    ast.UnaryOp,
                    ast.Constant,
                    ast.Add,
                    ast.Sub,
                    ast.Mult,
                    ast.Div,
                    ast.Pow,
                    ast.Mod,
                    ast.USub,
                    ast.UAdd,
                    ast.Load,
                ),
            ):
                if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
                    raise ValueError("Only numeric constants are permitted")
                continue
            if isinstance(node, ast.Name):
                is_single_var = len(node.id) == 1 and node.id.isalpha()
                is_allowed_symbol = (
                    node.id in self.SAFE_FUNCTIONS or node.id in self.SAFE_CONSTANTS
                )
                if not (is_single_var or is_allowed_symbol):
                    raise ValueError(f"Disallowed symbol: {node.id}")
                continue
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in self.SAFE_FUNCTIONS:
                    raise ValueError("Disallowed function call in math expression")
                if node.keywords:
                    raise ValueError("Keyword arguments not allowed in math expression")
                continue
            raise ValueError(f"Disallowed syntax in math expression: {type(node).__name__}")

    def _safe_parse_sympy(self, expr_str: str):
        self._validate_math_ast(expr_str)
        return parse_expr(expr_str, transformations=self.TRANSFORMATIONS)

    def evaluate(self, expression: str) -> dict:
        result = {
            "expression": expression,
            "result": None,
            "steps": "",
            "success": False,
            "error": "",
        }

        if not expression or not expression.strip():
            result["error"] = "Empty expression"
            return result

        cleaned = self._normalize_natural_language(expression.strip())

        try:
            if self._is_solve_request(cleaned):
                return self._handle_solve(cleaned, result)

            if self._is_derivative_request(cleaned):
                return self._handle_derivative(cleaned, result)

            if self._is_integral_request(cleaned):
                return self._handle_integral(cleaned, result)

            if self._is_simplify_request(cleaned):
                return self._handle_simplify(cleaned, result)

            return self._handle_expression(cleaned, result)

        except SympifyError as e:
            return self._fallback_eval(cleaned, result, str(e))
        except ZeroDivisionError:
            result["error"] = "Division by zero"
            return result
        except ValueError as e:
            result["error"] = str(e)
            return result
        except Exception as e:
            return self._fallback_eval(cleaned, result, str(e))

    def extract_math_from_query(self, query: str) -> Optional[str]:
        if not query or not query.strip():
            return None

        stripped = query.strip().rstrip("?.!")

        calculus_or_algebra = re.search(
            r"\b(solve|differentiate|derivative(?:\s+of)?|integrate|integral(?:\s+of)?|simplify)\s+(.+)",
            stripped,
            re.IGNORECASE,
        )
        if calculus_or_algebra:
            keyword = calculus_or_algebra.group(1).strip()
            body = self._strip_filler_words(calculus_or_algebra.group(2).strip())
            if self._looks_like_math(body) or any(w in keyword.lower() for w in ("solve", "derivative", "differentiate", "integral", "integrate", "simplify")):
                return f"{keyword} {body}"

        financial_expr = self._extract_financial_expression(stripped)
        if financial_expr:
            return financial_expr

        keyword_patterns = [
            re.compile(
                r"(?:calculate|compute|evaluate)\s+(.+)",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:what is|find|determine)\s+(.+)",
                re.IGNORECASE,
            ),
        ]

        for pattern in keyword_patterns:
            match = pattern.search(stripped)
            if match:
                candidate = self._strip_filler_words(match.group(1).strip())
                normalized = self._normalize_natural_language(candidate)
                if self._looks_like_math(normalized):
                    return normalized

        normalized_full = self._normalize_natural_language(stripped)
        math_expr_pattern = re.compile(
            r"((?:\d+(?:\.\d+)?\s*[\+\-\*/\^\=]\s*)+\d+(?:\.\d+)?)"
            r"|(\d+(?:\.\d+)?\s*[\+\-\*/\^]\s*\([\d\s\+\-\*/\^\(\)\.]+\))"
            r"|(\([\d\s\+\-\*/\^\(\)\.]+\)\s*[\+\-\*/\^]\s*\d+(?:\.\d+)?)"
        )

        match = math_expr_pattern.search(normalized_full)
        if match:
            return match.group(0).strip()

        return None

    def _extract_financial_expression(self, text: str) -> Optional[str]:
        lower = text.lower()
        is_compound = bool(re.search(r"\bcompound(?:ed|ing)?\b|\bcompound\s+interest\b", lower))
        is_simple = bool(re.search(r"\bsimple\s+interest\b", lower))
        if not (is_compound or is_simple):
            return None

        principal_match = re.search(
            r"(?:on|of|principal\s*(?:is|=|:)?)\s*(?:rs\.?|inr|usd|rupees?|[$₹€£])?\s*([\d,]+(?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )
        if not principal_match:
            principal_match = re.search(r"(?:rs\.?|inr|usd|[$₹€£])\s*([\d,]+(?:\.\d+)?)", text, re.IGNORECASE)
        rate_match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
        years_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b", lower)
        months_match = re.search(r"(\d+(?:\.\d+)?)\s*months?\b", lower)

        if not (principal_match and rate_match and (years_match or months_match)):
            return None

        principal_str = principal_match.group(1).replace(",", "")
        rate_str = rate_match.group(1)
        if years_match:
            years_expr = years_match.group(1)
        else:
            years_expr = f"({months_match.group(1)} / 12)"

        if is_simple:
            return f"{principal_str} * {rate_str} * {years_expr} / 100"

        periods = 1
        if re.search(r"\b(semi-?annually|half-?yearly|twice\s+a\s+year)\b", lower):
            periods = 2
        elif re.search(r"\bquarterly\b", lower):
            periods = 4
        elif re.search(r"\bmonthly\b", lower):
            periods = 12
        elif re.search(r"\bdaily\b", lower):
            periods = 365

        return f"{principal_str} * (1 + {rate_str} / (100 * {periods}))**({periods} * {years_expr})"

    def _strip_filler_words(self, text: str) -> str:
        cleaned = re.sub(r"^(?:the\s+(?:equation|expression|value\s+of|result\s+of)\s+)", "", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"^(?:the\s+)", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    def _normalize_natural_language(self, text: str) -> str:
        normalized = text
        normalized = re.sub(
            r"(\d+(?:\.\d+)?)\s*%\s*of\s+(\d+(?:\.\d+)?)",
            r"(\1 / 100) * \2",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(
            r"square\s+root\s+of\s+([0-9a-zA-Z\.\(\)]+)",
            r"sqrt(\1)",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(
            r"\bto\s+the\s+power\s+of\b",
            "**",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(
            r"(\d+(?:\.\d+)?|[a-zA-Z]\w*)\s+squared\b",
            r"(\1)**2",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(
            r"(\d+(?:\.\d+)?|[a-zA-Z]\w*)\s+cubed\b",
            r"(\1)**3",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(r"\btimes\b|\bmultiplied\s+by\b", "*", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bdivided\s+by\b|\bover\b", "/", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bplus\b", "+", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bminus\b", "-", normalized, flags=re.IGNORECASE)
        return normalized.strip()

    def _looks_like_math(self, text: str) -> bool:
        math_indicators = ["+", "-", "*", "/", "^", "=", "(", ")", "sqrt", "sin", "cos", "tan", "log", "**"]
        indicator_count = sum(1 for ind in math_indicators if ind in text)
        has_numbers = bool(re.search(r"\d", text))
        return indicator_count >= 1 and has_numbers

    def _is_solve_request(self, expression: str) -> bool:
        return bool(re.match(r"(?i)solve\s+", expression)) or "=" in expression

    def _is_derivative_request(self, expression: str) -> bool:
        return bool(re.match(r"(?i)(differentiate|derivative|d/d[a-z])\b", expression))

    def _is_integral_request(self, expression: str) -> bool:
        return bool(re.match(r"(?i)(integrate|integral)\b", expression))

    def _is_simplify_request(self, expression: str) -> bool:
        return bool(re.match(r"(?i)simplify\b", expression))

    def _handle_solve(self, expression: str, result: dict) -> dict:
        cleaned = re.sub(r"(?i)^solve\s+", "", expression).strip()
        cleaned = self._strip_filler_words(cleaned)

        if "=" in cleaned:
            parts = cleaned.split("=")
            left = parts[0].strip()
            right = parts[1].strip() if len(parts) > 1 else "0"
            free_vars = self._find_variables(f"{left} - ({right})")
            var = free_vars[0] if free_vars else symbols("x")
            expr = self._safe_parse_sympy(f"({left}) - ({right})")
        else:
            free_vars = self._find_variables(cleaned)
            var = free_vars[0] if free_vars else symbols("x")
            expr = self._safe_parse_sympy(cleaned)

        solutions = solve(expr, var)
        result["result"] = str(solutions)
        result["steps"] = f"Solving {expr} = 0 for {var} -> solutions: {solutions}"
        result["success"] = True
        return result

    def _handle_derivative(self, expression: str, result: dict) -> dict:
        cleaned = re.sub(r"(?i)^(differentiate|derivative|d/d[a-z])\s*(of)?\s*", "", expression).strip()
        cleaned = self._strip_filler_words(cleaned)

        match = re.match(r"(.+?)(?:\s+(?:with respect to|wrt|w\.r\.t\.?)\s+([a-zA-Z]))?$", cleaned)
        if match:
            expr_str = match.group(1).strip()
            var_name = match.group(2) if match.group(2) else None
        else:
            expr_str = cleaned
            var_name = None

        expr = self._safe_parse_sympy(expr_str)

        if var_name:
            var = Symbol(var_name)
        else:
            free_vars = self._find_variables(expr_str)
            var = free_vars[0] if free_vars else symbols("x")

        derivative = diff(expr, var)
        simplified = simplify(derivative)

        result["result"] = str(simplified)
        result["steps"] = f"d/d{var}({expr}) = {derivative} = {simplified}"
        result["success"] = True
        return result

    def _handle_integral(self, expression: str, result: dict) -> dict:
        cleaned = re.sub(r"(?i)^(integrate|integral)\s*(of)?\s*", "", expression).strip()
        cleaned = self._strip_filler_words(cleaned)

        definite_match = re.match(
            r"(.+?)\s+from\s+([-+]?\d+(?:\.\d+)?|[a-zA-Z]+)\s+to\s+([-+]?\d+(?:\.\d+)?|[a-zA-Z]+)(?:\s+(?:with respect to|wrt|w\.r\.t\.?|d)\s*([a-zA-Z]))?$",
            cleaned,
            flags=re.IGNORECASE,
        )

        if definite_match:
            expr_str = definite_match.group(1).strip()
            lower_str = definite_match.group(2).strip()
            upper_str = definite_match.group(3).strip()
            var_name = definite_match.group(4)

            expr = self._safe_parse_sympy(expr_str)
            lower = self._safe_parse_sympy(lower_str)
            upper = self._safe_parse_sympy(upper_str)

            if var_name:
                var = Symbol(var_name)
            else:
                free_vars = self._find_variables(expr_str)
                var = free_vars[0] if free_vars else symbols("x")

            integral_val = integrate(expr, (var, lower, upper))
            try:
                numeric_value = float(integral_val.evalf())
                result["result"] = numeric_value
                result["steps"] = f"∫[{lower} to {upper}]({expr})d{var} = {integral_val} = {numeric_value}"
            except (TypeError, ValueError):
                result["result"] = str(integral_val)
                result["steps"] = f"∫[{lower} to {upper}]({expr})d{var} = {integral_val}"
            result["success"] = True
            return result

        match = re.match(r"(.+?)(?:\s+(?:with respect to|wrt|w\.r\.t\.?|d)\s*([a-zA-Z]))?$", cleaned)
        if match:
            expr_str = match.group(1).strip()
            var_name = match.group(2) if match.group(2) else None
        else:
            expr_str = cleaned
            var_name = None

        expr = self._safe_parse_sympy(expr_str)

        if var_name:
            var = Symbol(var_name)
        else:
            free_vars = self._find_variables(expr_str)
            var = free_vars[0] if free_vars else symbols("x")

        integral = integrate(expr, var)
        simplified = simplify(integral)

        result["result"] = str(simplified)
        result["steps"] = f"∫({expr})d{var} = {integral} = {simplified}"
        result["success"] = True
        return result

    def _handle_simplify(self, expression: str, result: dict) -> dict:
        cleaned = re.sub(r"(?i)^simplify\s+", "", expression).strip()
        cleaned = self._strip_filler_words(cleaned)
        expr = self._safe_parse_sympy(cleaned)
        simplified = simplify(expr)
        result["result"] = str(simplified)
        result["steps"] = f"Simplified {expr} -> {simplified}"
        result["success"] = True
        return result

    def _handle_expression(self, expression: str, result: dict) -> dict:
        cleaned = expression.replace("^", "**")
        expr = self._safe_parse_sympy(cleaned)
        simplified = simplify(expr)

        if not simplified.free_symbols:
            numeric_value = float(simplified.evalf())
            result["result"] = numeric_value
            result["steps"] = f"Parsed: {expr}, Simplified: {simplified}, Value: {numeric_value}"
        else:
            result["result"] = str(simplified)
            result["steps"] = f"Parsed: {expr}, Simplified: {simplified}"

        result["success"] = True
        return result

    def _safe_ast_eval(self, node: ast.AST):
        if isinstance(node, ast.Expression):
            return self._safe_ast_eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in self.SAFE_CONSTANTS:
            return self.SAFE_CONSTANTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in self.SAFE_OPERATORS:
            left = self._safe_ast_eval(node.left)
            right = self._safe_ast_eval(node.right)
            return self.SAFE_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in self.SAFE_OPERATORS:
            operand = self._safe_ast_eval(node.operand)
            return self.SAFE_OPERATORS[type(node.op)](operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in self.SAFE_FUNCTIONS and not node.keywords:
                args = [self._safe_ast_eval(arg) for arg in node.args]
                return self.SAFE_FUNCTIONS[func_name](*args)
        raise ValueError("Unsupported mathematical operation")

    def _fallback_eval(self, expression: str, result: dict, original_error: str) -> dict:
        try:
            self._validate_math_ast(expression)
            cleaned = expression.replace("^", "**")
            tree = ast.parse(cleaned, mode="eval")
            numeric_result = self._safe_ast_eval(tree)
            result["result"] = numeric_result
            result["steps"] = f"Evaluated safely: {cleaned} = {numeric_result}"
            result["success"] = True
            return result
        except ZeroDivisionError:
            result["error"] = "Division by zero"
            return result
        except Exception:
            result["error"] = f"Could not evaluate expression: {original_error}"
            return result

    def _find_variables(self, expression: str) -> list:
        variable_pattern = re.compile(r"\b([a-zA-Z])\b")
        func_names = {
            "sin", "cos", "tan", "log", "exp", "sqrt", "abs",
            "asin", "acos", "atan", "sinh", "cosh", "tanh",
            "pi", "e", "E", "I", "S", "N", "O",
        }
        found = variable_pattern.findall(expression)
        variables = []
        seen = set()
        for v in found:
            if v not in func_names and v not in seen:
                variables.append(Symbol(v))
                seen.add(v)
        return variables
