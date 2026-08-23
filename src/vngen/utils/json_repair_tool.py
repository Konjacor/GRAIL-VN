import re
import json
from typing import Optional, Any
import logging

logger = logging.getLogger(__name__)


class JSONRepairTool:
    """
    强大的 JSON 修复工具
    
    支持多种修复策略：
    1. 标准 JSON 解析
    2. 提取 markdown 代码块
    3. 提取第一个 JSON 对象
    4. 第三方库修复（json_repair, dirtyjson, demjson3, json5）
    5. 自定义修复逻辑
    """

    @staticmethod
    def repair(json_str: str, log_errors: bool = True) -> dict:
        """
        综合修复 JSON 字符串
        
        Args:
            json_str: 待修复的 JSON 字符串
            log_errors: 是否记录错误日志
        
        Returns:
            dict: 解析后的字典
        
        Raises:
            ValueError: 所有修复方法都失败时抛出
        """
        if not json_str or not isinstance(json_str, str):
            raise ValueError("Invalid input: json_str must be a non-empty string")
        
        original_str = json_str[:200]  # 保存前 200 字符用于日志
        
        methods = [
            JSONRepairTool._try_standard,
            JSONRepairTool._extract_markdown_json,
            JSONRepairTool._extract_first_json_object,
            JSONRepairTool._try_with_json_repair,
            JSONRepairTool._try_with_dirtyjson,
            JSONRepairTool._try_with_demjson3,
            JSONRepairTool._try_with_json5,
            JSONRepairTool._try_custom_repair
        ]

        for method in methods:
            result = method(json_str)
            if result is not None:
                logger.info(f"JSON repair success using {method.__name__}")
                return result

        # 所有方法都失败，记录详细日志
        if log_errors:
            logger.error(f"All JSON repair methods failed. Input: {original_str}...")
        
        raise ValueError(f"Failed to parse JSON after all repair attempts. Input: {original_str}...")

    @staticmethod
    def _try_standard(json_str: str) -> Optional[dict]:
        """标准 JSON 解析"""
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _extract_markdown_json(json_str: str) -> Optional[dict]:
        """提取 markdown 代码块中的 JSON"""
        try:
            # 匹配 ```json ... ``` 或 ``` ... ```
            pattern = r'```(?:json)?\s*\n(.*?)\n```'
            match = re.search(pattern, json_str, re.DOTALL)
            if match:
                json_content = match.group(1).strip()
                return json.loads(json_content)
            return None
        except (json.JSONDecodeError, AttributeError):
            return None

    @staticmethod
    def _extract_first_json_object(json_str: str) -> Optional[dict]:
        """提取第一个 JSON 对象（处理 LLM 输出额外文本的情况）"""
        try:
            # 查找第一个 { 和对应的 }
            start = json_str.find('{')
            if start == -1:
                return None
            
            # 简单的括号匹配
            depth = 0
            for i in range(start, len(json_str)):
                if json_str[i] == '{':
                    depth += 1
                elif json_str[i] == '}':
                    depth -= 1
                    if depth == 0:
                        json_content = json_str[start:i+1]
                        return json.loads(json_content)
            
            return None
        except (json.JSONDecodeError, ValueError):
            return None

    @staticmethod
    def _try_with_json_repair(json_str: str) -> Optional[dict]:
        """
        使用 json_repair 修复复杂的 JSON 问题
        包括括号不匹配、引号缺失、注释等
        """
        try:
            from json_repair import repair_json
            repaired = repair_json(json_str)
            return json.loads(repaired)
        except ImportError:
            logger.debug("json_repair library not installed")
            return None
        except Exception as e:
            logger.debug(f"json_repair failed: {e}")
            return None

    @staticmethod
    def _try_with_dirtyjson(json_str: str) -> Optional[dict]:
        """使用 dirtyjson 解析宽松格式的 JSON"""
        try:
            import dirtyjson
            return dirtyjson.loads(json_str)
        except ImportError:
            logger.debug("dirtyjson library not installed")
            return None
        except Exception:
            return None

    @staticmethod
    def _try_with_demjson3(json_str: str) -> Optional[dict]:
        """使用 demjson3 解析和修复 JSON"""
        try:
            import demjson3
            return demjson3.decode(json_str)
        except ImportError:
            logger.debug("demjson3 library not installed")
            return None
        except Exception:
            return None

    @staticmethod
    def _try_with_json5(json_str: str) -> Optional[dict]:
        """使用 json5 解析 JSON5 格式（支持注释、尾随逗号等）"""
        try:
            import json5
            return json5.loads(json_str)
        except ImportError:
            logger.debug("json5 library not installed")
            return None
        except Exception:
            return None

    @staticmethod
    def _try_custom_repair(json_str: str) -> Optional[dict]:
        """
        自定义修复逻辑 - 专门处理括号不匹配和引号问题
        """
        try:
            fixed = JSONRepairTool._advanced_repair(json_str)
            return json.loads(fixed)
        except Exception:
            return None

    @staticmethod
    def _advanced_repair(json_str: str) -> str:
        """
        高级修复：处理复杂的结构问题
        """
        fixed = json_str.strip()

        # 1. 移除可能的代码块标记
        fixed = re.sub(r'```json\s*', '', fixed)
        fixed = re.sub(r'\s*```', '', fixed)

        # 2. 提取第一个 JSON 对象（如果有额外文本）
        start = fixed.find('{')
        if start > 0:
            fixed = fixed[start:]

        # 3. 平衡大括号
        open_braces = fixed.count('{')
        close_braces = fixed.count('}')
        if open_braces > close_braces:
            fixed += '}' * (open_braces - close_braces)
        elif close_braces > open_braces:
            # 移除多余的右括号
            excess = close_braces - open_braces
            for _ in range(excess):
                fixed = fixed.rsplit('}', 1)[0]

        # 4. 平衡中括号
        open_brackets = fixed.count('[')
        close_brackets = fixed.count(']')
        if open_brackets > close_brackets:
            fixed += ']' * (open_brackets - close_brackets)
        elif close_brackets > open_brackets:
            excess = close_brackets - open_brackets
            for _ in range(excess):
                fixed = fixed.rsplit(']', 1)[0]

        # 5. 为未加引号的键添加引号
        # 匹配模式: { key: 或 , key:
        pattern = r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)(\s*:)'

        def add_quotes(match):
            return f'{match.group(1)}"{match.group(2)}"{match.group(3)}'

        fixed = re.sub(pattern, add_quotes, fixed)

        # 6. 修复数组中的尾随逗号
        fixed = re.sub(r',\s*\]', ']', fixed)

        # 7. 修复对象中的尾随逗号
        fixed = re.sub(r',\s*}', '}', fixed)

        # 8. 修复缺失的逗号（在 } 和 { 之间）
        fixed = re.sub(r'\}\s*\{', '},{', fixed)

        # 9. 修复缺失的逗号（在 ] 和 [ 之间）
        fixed = re.sub(r'\]\s*\[', '],[', fixed)

        # 10. 统一字符串引号（单引号转双引号）
        # 注意：这个处理比较简单，可能在某些情况下不准确
        # 只转换键值对中的单引号
        fixed = re.sub(r"'([^']*)'(\s*:)", r'"\1"\2', fixed)  # 键
        fixed = re.sub(r":\s*'([^']*)'", r': "\1"', fixed)    # 值

        return fixed


# 全局 JSON 修复工具实例
json_repair_tool = JSONRepairTool()


# 便捷函数
def safe_json_loads(json_str: str, default: Any = None) -> Any:
    """
    安全的 JSON 解析函数
    
    Args:
        json_str: JSON 字符串
        default: 解析失败时返回的默认值
    
    Returns:
        解析后的对象，失败时返回 default
    """
    try:
        return json_repair_tool.repair(json_str, log_errors=False)
    except (ValueError, Exception):
        return default
