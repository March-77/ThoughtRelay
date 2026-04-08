"""ClassEval 代码评估: 提取方法、组装类、执行测试。"""

import re
import subprocess
import sys
import tempfile
import textwrap
from typing import Dict, List, Optional


def extract_method_code(text: str, method_name: str) -> str:
    """Extract a single method definition from generated text.

    Handles:
    1. Markdown code fences (```python ... ```)
    2. Raw method definition with def keyword
    3. Bare method body (no def line)

    Returns the method code (def line + body) indented at class level (4 spaces).
    """
    # 如果存在 markdown 围栏则去除
    fenced = re.findall(r"```(?:python)?\s*\n?(.*?)```", text, re.DOTALL)
    if fenced:
        code = fenced[-1].strip()
    else:
        code = text.strip()

    # 如果输出包含方法定义，则提取它
    # 匹配 'def method_name('，可能有前导空白
    pattern = rf"^(\s*def\s+{re.escape(method_name)}\s*\(.*)"
    match = re.search(pattern, code, re.MULTILINE | re.DOTALL)
    if match:
        # 从 def 行提取到末尾，或直到下一个顶层 def
        method_block = match.group(0)
        # 找到相同或更低缩进级别的下一个 def 的起始位置
        lines = method_block.split("\n")
        if lines:
            # 确定 def 行的缩进
            def_indent = len(lines[0]) - len(lines[0].lstrip())
            result_lines = [lines[0]]
            for line in lines[1:]:
                stripped = line.lstrip()
                if stripped.startswith("def ") or stripped.startswith("class "):
                    current_indent = len(line) - len(stripped)
                    if current_indent <= def_indent and stripped:
                        break
                result_lines.append(line)
            code = "\n".join(result_lines)

    # 将缩进规范化为 4 个空格（类级别方法）
    code = textwrap.dedent(code)
    # 重新缩进为 4 个空格
    lines = code.split("\n")
    indented_lines = []
    for line in lines:
        if line.strip():
            indented_lines.append("    " + line)
        else:
            indented_lines.append("")
    return "\n".join(indented_lines).rstrip()


def extract_class_code(text: str, class_name: str) -> str:
    """Extract a complete class definition from generated text.

    Used by the direct pipeline where the model generates the entire class.
    """
    # 如果存在 markdown 围栏则去除
    fenced = re.findall(r"```(?:python)?\s*\n?(.*?)```", text, re.DOTALL)
    if fenced:
        code = fenced[-1].strip()
    else:
        code = text.strip()

    # 尝试找到类定义
    pattern = rf"^(\s*class\s+{re.escape(class_name)}\s*[\(:].*)"
    match = re.search(pattern, code, re.MULTILINE | re.DOTALL)
    if match:
        return match.group(0).strip()

    # 如果没有找到类定义，返回整个代码块
    return code


def assemble_class(
    class_name: str,
    skeleton: str,
    generated_methods: Dict[str, str],
    import_statement: str,
    methods_info: Optional[List[Dict]] = None,
) -> str:
    """Assemble generated methods into a complete class.

    Uses the skeleton's structure (class header + constructor + field init) as
    the base, then appends each generated method. This avoids fragile
    regex-based stub replacement since ClassEval skeletons have highly variable
    formatting (decorators, docstrings, static methods, empty bodies, etc.).

    Args:
        class_name: Name of the class
        skeleton: Original class skeleton (may include imports at top)
        generated_methods: {method_name: method_code} from generation.
            Each value should be the complete method with proper class-level
            indentation (4 spaces for def, 8 for body).
        import_statement: Import statements to prepend
        methods_info: Optional list of method dicts (with 'method_name' and
            'dependencies'). Used to determine which methods are @staticmethod.

    Returns:
        Complete executable class code with imports.
    """
    # 从骨架中提取类头和构造函数。
    # 到（但不包括）第一个非 __init__ 方法定义的所有内容。
    lines = skeleton.split("\n")
    header_lines = []
    i = 0

    # 收集导入和类前导部分（注释、装饰器、类定义）
    # 直到我们到达第一个方法定义
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # 检查这是否是方法定义（非 __init__）
        if re.match(r"    def\s+(?!__init__)\w+\s*\(", line):
            break
        # 检查这是否是非 init 方法前的装饰器
        if stripped.startswith("@") and i + 1 < len(lines):
            next_line = lines[i + 1]
            if re.match(r"    def\s+(?!__init__)\w+\s*\(", next_line):
                break

        header_lines.append(line)
        i += 1

    header = "\n".join(header_lines).rstrip()

    # 从骨架构建方法名 -> 装饰器映射
    decorators = {}
    for j, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("@") and j + 1 < len(lines):
            next_stripped = lines[j + 1].strip()
            m = re.match(r"def\s+(\w+)\s*\(", next_stripped)
            if m:
                decorators[m.group(1)] = line  # 保留原始缩进

    # 附加生成的方法
    method_sections = []
    for method_name, method_code in generated_methods.items():
        if not method_code or not method_code.strip():
            continue
        section = ""
        # Add decorator if the skeleton had one for this method
        if method_name in decorators:
            decorator_line = decorators[method_name]
            # 仅在生成代码尚未包含时添加
            if "@" not in method_code.split("\n")[0]:
                section = decorator_line + "\n"
        section += method_code
        method_sections.append(section)

    class_code = header
    if method_sections:
        class_code += "\n\n" + "\n\n".join(method_sections)
    class_code = class_code.rstrip() + "\n"

    # 确保导入存在
    if import_statement.strip():
        for line in reversed(import_statement.strip().split("\n")):
            line = line.strip()
            if line and line not in class_code:
                class_code = line + "\n" + class_code

    return class_code


def execute_tests(
    class_code: str,
    test_code: str,
    import_statement: str,
    timeout: int = 30,
) -> Dict:
    """Execute generated class code against test cases in a subprocess.

    Args:
        class_code: The complete class code (with imports already included)
        test_code: The test code from ClassEval
        import_statement: Import statements (prepended to test code if needed)
        timeout: Maximum execution time in seconds

    Returns:
        Dict with 'passed' (bool), 'error' (str or None),
        'tests_passed' (int), 'tests_total' (int)
    """
    # class_code 已经由 assemble_class 添加了导入。
    # 测试代码可能需要相同的导入。
    full_code = class_code + "\n\n" + test_code

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=True, encoding="utf-8"
    ) as f:
        f.write(full_code)
        f.flush()

        try:
            result = subprocess.run(
                [sys.executable, f.name],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if result.returncode == 0:
                return {
                    "passed": True,
                    "error": None,
                    "stdout": result.stdout.strip()[:500] if result.stdout else "",
                }
            else:
                error = result.stderr.strip()
                if len(error) > 500:
                    error = error[:500] + "..."
                return {"passed": False, "error": error, "stdout": ""}
        except subprocess.TimeoutExpired:
            return {"passed": False, "error": f"Timeout after {timeout}s", "stdout": ""}
        except Exception as e:
            return {"passed": False, "error": str(e), "stdout": ""}


def build_test_code(test_code: str, class_name: str) -> str:
    """Build executable test code from ClassEval test field.

    The test field already contains `import unittest` and TestCase classes.
    We append a unittest.main() call if not present.
    """
    code = test_code.strip()
    if "unittest.main()" not in code:
        code += "\n\nif __name__ == '__main__':\n    unittest.main()\n"
    return code


def check_correct(
    class_code: str,
    test_code: str,
    import_statement: str,
    timeout: int = 30,
) -> Dict:
    """Full evaluation pipeline: execute class code against tests.

    Returns:
        Dict with 'passed', 'error', 'code' (the class code)
    """
    result = execute_tests(class_code, test_code, import_statement, timeout=timeout)
    result["code"] = class_code
    return result


def compute_accuracy(results: List[Dict]) -> Dict:
    """计算类级别通过率。"""
    total = len(results)
    if total == 0:
        return {"pass_at_1": 0.0, "passed": 0, "total": 0}

    passed = sum(1 for r in results if r.get("correct", False))
    return {
        "pass_at_1": passed / total,
        "passed": passed,
        "total": total,
    }


def compute_method_accuracy(results: List[Dict]) -> Dict:
    """计算所有类的方法级别通过率。"""
    total_methods = 0
    passed_methods = 0
    for r in results:
        method_results = r.get("method_results", {})
        for method_name, method_passed in method_results.items():
            total_methods += 1
            if method_passed:
                passed_methods += 1
    if total_methods == 0:
        return {"method_pass_rate": 0.0, "methods_passed": 0, "methods_total": 0}
    return {
        "method_pass_rate": passed_methods / total_methods,
        "methods_passed": passed_methods,
        "methods_total": total_methods,
    }
