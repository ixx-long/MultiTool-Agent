"""
数学计算工具。
基于 sympy 提供安全的数学表达式求值能力，
支持基本运算、三角函数、对数、方程求解等。
"""

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool
import sympy

from app.utils import setup_logging, safe_tool_result

logger = setup_logging(__name__)


class CalculatorInput(BaseModel):
    """
    数学计算参数。
    """
    expression: str = Field(
        description="数学表达式，如 '2 + 3 * 4'、'sqrt(16)'、'sin(pi/2)'、'solve(x**2 - 4, x)'",
    )
    operation: str = Field(
        default="eval",
        description="操作类型：'eval'（求值）、'simplify'（化简）、'solve'（解方程）、'expand'（展开）",
    )


def _calculate(expression: str, operation: str = "eval") -> str:
    """
    执行数学计算。

    Args:
        expression: 数学表达式字符串。
        operation: 操作类型。

    Returns:
        计算结果字符串。
    """
    try:
        expr = expression.strip()

        if operation == "eval":
            # sympify 将字符串转为 sympy 表达式，evalf 求数值
            result = sympy.sympify(expr).evalf(10)
            return f"计算结果：{expr} = {result}"

        elif operation == "simplify":
            result = sympy.simplify(sympy.sympify(expr))
            return f"化简结果：{expr} 化简为 {result}"

        elif operation == "solve":
            # 支持 solve(x**2 - 4, x) 格式，需特殊解析
            if "," in expr:
                parts = expr.split(",", 1)
                eq_str = parts[0].strip()
                var_str = parts[1].strip()
            else:
                eq_str = expr
                var_str = "x"
            eq = sympy.sympify(eq_str)
            var = sympy.Symbol(var_str)
            solutions = sympy.solve(eq, var)
            if not solutions:
                return f"方程 {eq_str} = 0 无解"
            return f"方程求解：{eq_str} = 0 的解为 {solutions}"

        elif operation == "expand":
            result = sympy.expand(sympy.sympify(expr))
            return f"展开结果：{expr} 展开为 {result}"

        else:
            return safe_tool_result(
                False,
                "支持的操作：eval（求值）、simplify（化简）、solve（解方程）、expand（展开）",
                f"不支持的操作类型 '{operation}'",
            )

    except (sympy.SympifyError, SyntaxError, TypeError) as e:
        logger.warning(f"数学表达式解析失败: expression={expression}, error={e}")
        return safe_tool_result(
            False,
            f"无法解析表达式 '{expression}'。请检查语法是否正确。示例：'2+3*4'、'sqrt(16)'、'sin(pi/2)'",
            str(e),
        )
    except Exception as e:
        logger.error(f"数学计算异常: {e}", exc_info=True)
        return safe_tool_result(False, "计算出错，请重试或换一个表达式", str(e))


calculator_tool = StructuredTool.from_function(
    func=_calculate,
    name="calculator",
    description=(
        "数学计算工具。支持："
        "1) 表达式求值（eval）- 计算数值结果，如 '2+3*4'、'sqrt(2)'、'sin(pi/4)'；"
        "2) 表达式化简（simplify）- 如 '(x+1)**2 - x**2'；"
        "3) 解方程（solve）- 如 'x**2-4, x' 求解 x^2-4=0；"
        "4) 表达式展开（expand）- 如 '(x+1)*(x-1)'。"
    ),
    args_schema=CalculatorInput,
)
