import ast
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Tuple


class CodeExecutor:
    BLOCKED_IMPORTS = frozenset({
        "os", "sys", "subprocess", "socket", "shutil",
        "importlib", "ctypes", "signal", "pathlib", "urllib",
        "http", "ftplib", "pickle", "marshal", "pty",
    })

    ALLOWED_IMPORTS = frozenset({
        "math", "random", "string", "collections", "itertools",
        "functools", "json", "re", "datetime", "typing",
        "decimal", "fractions", "statistics",
    })

    BLOCKED_BUILTINS = frozenset({
        "exec", "eval", "compile", "__import__", "breakpoint",
        "open", "input", "getattr", "setattr", "delattr",
        "globals", "locals", "vars", "dir",
    })

    BLOCKED_ATTRIBUTES = frozenset({
        "__subclasses__", "__bases__", "__globals__",
        "__code__", "__builtins__", "__import__", "__class__",
        "__mro__", "__dict__",
    })

    def extract_code_from_text(self, text: str) -> Optional[str]:
        if not text:
            return None
        match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None

    def execute(self, code: str, timeout: int = 10) -> dict:
        result = {
            "stdout": "",
            "stderr": "",
            "success": False,
            "execution_time_ms": 0.0,
            "error": "",
        }

        if not code or not code.strip():
            result["error"] = "Empty code"
            return result

        is_safe, safety_message = self.is_safe(code)
        if not is_safe:
            result["error"] = f"Code safety check failed: {safety_message}"
            return result

        temp_file = None
        try:
            temp_dir = Path(tempfile.gettempdir())
            temp_file = temp_dir / f"neuroroute_exec_{time.time_ns()}.py"

            temp_file.write_text(code, encoding="utf-8")

            start_time = time.perf_counter()

            proc = subprocess.run(
                [sys.executable, "-I", str(temp_file)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(temp_dir),
            )

            elapsed_ms = (time.perf_counter() - start_time) * 1000

            result["stdout"] = proc.stdout
            result["stderr"] = proc.stderr
            result["execution_time_ms"] = round(elapsed_ms, 2)
            result["success"] = proc.returncode == 0

            if proc.returncode != 0 and not result["error"]:
                result["error"] = proc.stderr.strip()

        except subprocess.TimeoutExpired:
            result["error"] = f"Execution timed out after {timeout} seconds"
            result["execution_time_ms"] = timeout * 1000.0
        except Exception as e:
            result["error"] = f"Execution failed: {str(e)}"
        finally:
            if temp_file is not None:
                try:
                    if temp_file.exists():
                        temp_file.unlink()
                except Exception:
                    pass

        return result

    def is_safe(self, code: str) -> Tuple[bool, str]:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"Syntax error: {str(e)}"

        for node in ast.walk(tree):
            check_result = self._check_imports(node)
            if check_result is not None:
                return check_result

            check_result = self._check_dangerous_calls(node)
            if check_result is not None:
                return check_result

            check_result = self._check_dangerous_attributes(node)
            if check_result is not None:
                return check_result

        return True, "Code passed safety checks"

    def _check_imports(self, node: ast.AST):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module_root = alias.name.split(".")[0]
                if module_root in self.BLOCKED_IMPORTS:
                    return False, f"Blocked import: {alias.name}"
                if module_root not in self.ALLOWED_IMPORTS:
                    return False, f"Disallowed import: {alias.name}"

        if isinstance(node, ast.ImportFrom):
            if node.module:
                module_root = node.module.split(".")[0]
                if module_root in self.BLOCKED_IMPORTS:
                    return False, f"Blocked import: {node.module}"
                if module_root not in self.ALLOWED_IMPORTS:
                    return False, f"Disallowed import: {node.module}"

        return None

    def _check_dangerous_calls(self, node: ast.AST):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in self.BLOCKED_BUILTINS:
                    return False, f"Blocked builtin call: {node.func.id}"
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in self.BLOCKED_BUILTINS:
                    return False, f"Blocked call: {node.func.attr}"
        return None

    def _check_dangerous_attributes(self, node: ast.AST):
        if isinstance(node, ast.Attribute):
            if node.attr in self.BLOCKED_ATTRIBUTES:
                return False, f"Blocked attribute access: {node.attr}"
        return None
