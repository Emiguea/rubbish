import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from class_utils import normalize_class_name, ClassNameMapper, suggest_close_class

print("=" * 60)
print("Testing normalize_class_name function")
print("=" * 60)

test_cases = [
    'Recyclable',
    'RECYCLABLE', 
    'recyclable',
    '  Recyclable  ',
    're-cyclable',
    're_cyclable',
    're  cyclable',
    '可回收物',
    '  可回收物  ',
    '0',
    0,
    1,
    'Kitchen-Waste',
    'food_waste',
]

print("\nTest Results:")
print("-" * 60)
for name in test_cases:
    normalized = normalize_class_name(name)
    print(f"  Input: {repr(name):25} -> Normalized: {repr(normalized)}")

print("\n" + "=" * 60)
print("Testing ClassNameMapper class")
print("=" * 60)

from train_config import train_config

mapper = ClassNameMapper(train_config.CLASS_TO_IDX, train_config.IDX_TO_CLASS)

test_names = [
    'Recyclable',
    'HAZARDOUS',
    'kitchen-waste',
    'Other_Trash',
    '可回收物',
    '有害垃圾',
    '0',
    1,
    'unknown_folder',
    'recyclabe',
    'hazrdous',
    'kitcen',
]

print("\nTest Results:")
print("-" * 60)
for name in test_names:
    idx, norm = mapper.get_idx(name)
    if idx is not None:
        class_name = train_config.IDX_TO_CLASS[idx]
        print(f"  Input: {repr(name):25} -> idx={idx}, class={class_name}")
    else:
        suggestions = mapper.suggest(name, n=3, cutoff=0.4)
        if suggestions:
            print(f"  Input: {repr(name):25} -> 未识别, 建议: {mapper.format_suggestions(suggestions)}")
        else:
            print(f"  Input: {repr(name):25} -> 未识别, 无匹配建议")

print("\n" + "=" * 60)
print("Testing data_loader imports")
print("=" * 60)

try:
    from data_loader import GarbageDataset, MultiViewRGBDataset, DepthProcessor
    print("\n  ✓ Successfully imported GarbageDataset")
    print("  ✓ Successfully imported MultiViewRGBDataset")
    print("  ✓ Successfully imported DepthProcessor")
except Exception as e:
    print(f"\n  ✗ Import failed: {e}")

print("\n" + "=" * 60)
print("All tests completed!")
print("=" * 60)
