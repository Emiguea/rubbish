import difflib
import re
from typing import Dict, List, Optional, Tuple, Any


def normalize_class_name(name: Any) -> str:
    """
    归一化类别名称，统一处理大小写、空格、连字符、下划线等。
    
    处理规则：
    1. 如果是数字或数字字符串，转换为整数后返回字符串形式
    2. 去除首尾空白
    3. 转换为小写
    4. 将连字符(-)、下划线(_)、多个空格替换为单个空格
    5. 再次去除首尾空白
    
    Args:
        name: 输入的类别名称（可以是字符串、整数等）
        
    Returns:
        归一化后的类别名称字符串
    """
    if isinstance(name, int):
        return str(name)
    
    if not isinstance(name, str):
        name = str(name)
    
    try:
        idx = int(name)
        return str(idx)
    except ValueError:
        pass
    
    name = name.strip()
    name = name.lower()
    name = re.sub(r'[-_\s]+', ' ', name)
    name = name.strip()
    
    return name


def get_normalized_class_mapping(original_mapping: Dict[Any, int]) -> Dict[str, int]:
    """
    将原始类别映射转换为归一化键的映射。
    
    Args:
        original_mapping: 原始的类别映射字典
        
    Returns:
        归一化键的类别映射字典
    """
    normalized = {}
    for key, value in original_mapping.items():
        normalized_key = normalize_class_name(key)
        if normalized_key not in normalized:
            normalized[normalized_key] = value
    
    return normalized


def get_class_idx(
    name: Any,
    class_mapping: Dict[Any, int],
    normalized_mapping: Optional[Dict[str, int]] = None
) -> Tuple[Optional[int], Optional[str]]:
    """
    获取类别索引，支持多种匹配方式。
    
    匹配优先级：
    1. 精确匹配原始键
    2. 归一化后匹配
    3. 尝试转换为整数匹配
    
    Args:
        name: 输入的类别名称
        class_mapping: 原始的类别映射字典
        normalized_mapping: 预计算的归一化映射（可选）
        
    Returns:
        (类别索引, 归一化后的名称) - 如果匹配失败，索引为 None
    """
    if normalized_mapping is None:
        normalized_mapping = get_normalized_class_mapping(class_mapping)
    
    normalized_name = normalize_class_name(name)
    
    if name in class_mapping:
        return class_mapping[name], normalized_name
    
    if normalized_name in normalized_mapping:
        return normalized_mapping[normalized_name], normalized_name
    
    try:
        idx = int(name)
        if idx in class_mapping:
            return class_mapping[idx], normalized_name
    except (ValueError, TypeError):
        pass
    
    try:
        idx = int(normalized_name)
        if idx in class_mapping:
            return class_mapping[idx], normalized_name
    except (ValueError, TypeError):
        pass
    
    return None, normalized_name


def suggest_close_class(
    name: str,
    valid_classes: List[str],
    n: int = 3,
    cutoff: float = 0.6
) -> List[str]:
    """
    使用模糊匹配建议最可能的类别。
    
    Args:
        name: 输入的未知名称
        valid_classes: 有效的类别名称列表
        n: 返回的建议数量
        cutoff: 匹配阈值（0-1）
        
    Returns:
        匹配的类别名称列表
    """
    normalized_name = normalize_class_name(name)
    normalized_valid = [normalize_class_name(c) for c in valid_classes]
    
    name_to_original = {normalize_class_name(c): c for c in valid_classes}
    
    matches = difflib.get_close_matches(
        normalized_name,
        normalized_valid,
        n=n,
        cutoff=cutoff
    )
    
    return [name_to_original[m] for m in matches]


def get_all_class_names(class_mapping: Dict[Any, int], idx_to_class: Dict[int, str]) -> List[str]:
    """
    获取所有有效的类别名称列表。
    
    Args:
        class_mapping: 类别到索引的映射
        idx_to_class: 索引到类别名称的映射
        
    Returns:
        所有唯一的类别名称列表
    """
    unique_classes = set()
    
    for idx, class_name in idx_to_class.items():
        unique_classes.add(class_name)
    
    for key in class_mapping.keys():
        if isinstance(key, str) and not key.isdigit():
            unique_classes.add(key)
    
    return list(unique_classes)


def format_suggestions(suggestions: List[str], idx_to_class: Dict[int, str]) -> str:
    """
    格式化建议列表为可读字符串。
    
    Args:
        suggestions: 建议的类别名称列表
        idx_to_class: 索引到类别名称的映射
        
    Returns:
        格式化后的字符串
    """
    if not suggestions:
        return "无匹配建议"
    
    formatted = []
    for suggestion in suggestions:
        normalized = normalize_class_name(suggestion)
        
        for idx, class_name in idx_to_class.items():
            if normalize_class_name(class_name) == normalized:
                formatted.append(f"{class_name} (idx={idx})")
                break
        else:
            formatted.append(suggestion)
    
    return ", ".join(formatted)


class ClassNameMapper:
    """
    类别名称映射器，封装所有类别相关的操作。
    """
    
    def __init__(self, class_mapping: Dict[Any, int], idx_to_class: Dict[int, str]):
        """
        初始化类别名称映射器。
        
        Args:
            class_mapping: 类别名称到索引的映射
            idx_to_class: 索引到类别名称的映射
        """
        self.original_mapping = class_mapping
        self.idx_to_class = idx_to_class
        self.normalized_mapping = get_normalized_class_mapping(class_mapping)
        self.valid_classes = get_all_class_names(class_mapping, idx_to_class)
    
    def get_idx(self, name: Any) -> Tuple[Optional[int], Optional[str]]:
        """
        获取类别索引。
        
        Args:
            name: 类别名称
            
        Returns:
            (类别索引, 归一化名称)
        """
        return get_class_idx(name, self.original_mapping, self.normalized_mapping)
    
    def suggest(self, name: str, n: int = 3, cutoff: float = 0.6) -> List[str]:
        """
        建议最可能的类别。
        
        Args:
            name: 未知名称
            n: 建议数量
            cutoff: 匹配阈值
            
        Returns:
            建议的类别列表
        """
        return suggest_close_class(name, self.valid_classes, n, cutoff)
    
    def get_class_name(self, idx: int) -> Optional[str]:
        """
        根据索引获取类别名称。
        
        Args:
            idx: 类别索引
            
        Returns:
            类别名称，如果不存在则返回 None
        """
        return self.idx_to_class.get(idx)
    
    def format_suggestions(self, suggestions: List[str]) -> str:
        """
        格式化建议列表。
        
        Args:
            suggestions: 建议列表
            
        Returns:
            格式化后的字符串
        """
        return format_suggestions(suggestions, self.idx_to_class)
