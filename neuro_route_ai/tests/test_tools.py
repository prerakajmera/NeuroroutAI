from tools.calculator import Calculator
from tools.code_executor import CodeExecutor


def test_calculator_arithmetic_and_natural_language():
    calc = Calculator()

    expr1 = calc.extract_math_from_query("What is 247 times 83?")
    res1 = calc.evaluate(expr1)
    assert res1["success"] is True
    assert res1["result"] == 20501.0

    expr2 = calc.extract_math_from_query("Calculate 15% of 340.")
    res2 = calc.evaluate(expr2)
    assert res2["success"] is True
    assert res2["result"] == 51.0

    expr3 = calc.extract_math_from_query("What is 2 to the power of 10?")
    res3 = calc.evaluate(expr3)
    assert res3["success"] is True
    assert res3["result"] == 1024.0

    expr4 = calc.extract_math_from_query("Calculate the square root of 144.")
    res4 = calc.evaluate(expr4)
    assert res4["success"] is True
    assert res4["result"] == 12.0


def test_calculator_algebra_and_calculus():
    calc = Calculator()

    solve_expr = calc.extract_math_from_query("Solve the equation x^2 - 5x + 6 = 0.")
    solve_res = calc.evaluate(solve_expr)
    assert solve_res["success"] is True
    assert "2" in solve_res["result"] and "3" in solve_res["result"]

    int_expr = calc.extract_math_from_query("Calculate the integral of x^2 from 0 to 5.")
    int_res = calc.evaluate(int_expr)
    assert int_res["success"] is True
    assert abs(float(int_res["result"]) - (125.0 / 3.0)) < 0.01

    diff_expr = calc.extract_math_from_query("Find the derivative of x^3.")
    diff_res = calc.evaluate(diff_expr)
    assert diff_res["success"] is True
    assert "3*x**2" in diff_res["result"]


def test_calculator_error_handling():
    calc = Calculator()

    empty_res = calc.evaluate("")
    assert empty_res["success"] is False

    div_zero = calc.evaluate("10 / 0")
    assert div_zero["success"] is False or "zoo" in str(div_zero["result"])

    bad_expr = calc.evaluate("__import__('os').system('echo hi')")
    assert bad_expr["success"] is False


def test_code_executor_safe_execution():
    executor = CodeExecutor()

    res = executor.execute("import math\nprint(math.factorial(5))")
    assert res["success"] is True
    assert res["stdout"].strip() == "120"


def test_code_executor_blocks_dangerous_operations():
    executor = CodeExecutor()

    for dangerous in [
        "import os\nos.listdir('.')",
        "import subprocess\nsubprocess.run(['dir'])",
        "open('secret.txt', 'w').write('x')",
        "eval('1+1')",
        "__import__('os').system('whoami')",
        "x = ().__class__.__bases__[0].__subclasses__()",
    ]:
        res = executor.execute(dangerous)
        assert res["success"] is False
        assert "safety check failed" in res["error"].lower()


def test_code_executor_timeout_and_empty():
    executor = CodeExecutor()

    empty_res = executor.execute("   ")
    assert empty_res["success"] is False

    timeout_res = executor.execute("while True:\n    pass", timeout=1)
    assert timeout_res["success"] is False
    assert "timed out" in timeout_res["error"].lower()


def test_calculator_financial_word_problems():
    calc = Calculator()

    ci_expr = calc.extract_math_from_query(
        "Calculate the compound interest on ₹10,000 at 10% annual interest for 2 years, compounded annually. Show the calculation."
    )
    assert ci_expr is not None
    ci_res = calc.evaluate(ci_expr)
    assert ci_res["success"] is True
    assert abs(float(ci_res["result"]) - 12100.0) < 0.01

    semi_expr = calc.extract_math_from_query(
        "Calculate compound interest on $1,000 at 10% for 1 year compounded semi-annually."
    )
    assert semi_expr is not None
    semi_res = calc.evaluate(semi_expr)
    assert semi_res["success"] is True
    assert abs(float(semi_res["result"]) - 1102.5) < 0.01

    si_expr = calc.extract_math_from_query(
        "Calculate simple interest on 5,000 at 8% for 3 years."
    )
    assert si_expr is not None
    si_res = calc.evaluate(si_expr)
    assert si_res["success"] is True
    assert abs(float(si_res["result"]) - 1200.0) < 0.01
