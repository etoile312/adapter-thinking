import json
import os
from typing import List, Dict

# ===================== 配置项 =====================
RAW_DATA_PATH = r""
CLEANED_DATA_PATH = r""
'''
AGE_MIN = 1
AGE_MAX = 120
MIN_BLOOD_SUGAR_RECORDS = 10
'''
REQUIRED_FIELDS = ["血糖记录", "饮食记录", "处方信息", "化验信息"]

# ===================== 核心清洗函数 =====================
def load_json_file(file_path: str) -> List[Dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def filter_patients(raw_data: List[Dict]) -> (List[Dict], Dict):
    """过滤患者数据，返回清洗后数据+剔除统计"""
    cleaned_data = []
    exclude_stats = {
        "原始总患者数": len(raw_data),
        "清洗后患者数": 0
    }

    for idx, patient in enumerate(raw_data):
        try:
            missing_field = None
            for field in REQUIRED_FIELDS:
                if field not in patient or not patient[field]:
                    missing_field = field
                    break 
            if missing_field:
                continue
           
            '''
            # 1. 校验基础信息是否存在
            if "基础信息" not in patient or not patient["基础信息"]:
                continue              
            # 2. 提取性别（u_patient数组取第一个元素）
            u_patient = patient["基础信息"].get("u_patient", [])
            if not u_patient or not isinstance(u_patient, list):
                continue
            patient_base = u_patient[0]
            gender = patient_base.get("性别", "")
            # 校验性别
            if gender not in ["男", "女"]:
                continue

            # 3. 提取年龄并校验
            age = patient_base.get("年龄")
            # 处理年龄为非数字的情况（如字符串、null）
            if not isinstance(age, (int, float)):
                continue
            if age < AGE_MIN or age > AGE_MAX:
                continue

            # 4. 校验血糖记录数
            blood_sugar_records = patient.get("血糖记录", [])
            if not isinstance(blood_sugar_records, list):
                blood_sugar_records = []
            record_count = len(blood_sugar_records)
            if record_count < MIN_BLOOD_SUGAR_RECORDS:
                continue     '''

            cleaned_data.append(patient)

        except Exception as e:
            continue

    # 更新清洗后数量
    exclude_stats["清洗后患者数"] = len(cleaned_data)
    return cleaned_data, exclude_stats

def save_cleaned_data(cleaned_data: List[Dict], save_path: str):
    """保存清洗后的数据，确保目录存在"""
    # 创建保存目录（如果不存在）
    save_dir = os.path.dirname(save_path)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    # 保存JSON（格式化，便于查看）
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 清洗后数据已保存至：{save_path}")

def print_stats(stats: Dict):
    print(f"原始总患者数：{stats['原始总患者数']}")
    print(f"清洗后患者数：{stats['清洗后患者数']}")


if __name__ == "__main__":
    try:
        print("📥 开始加载原始患者数据...")
        raw_data = load_json_file(RAW_DATA_PATH)
        print(f"✅ 加载完成，原始患者数：{len(raw_data)}")

        print("\n🔍 开始过滤异常患者数据...")
        cleaned_data, exclude_stats = filter_patients(raw_data)

        print("\n💾 开始保存清洗后数据...")
        save_cleaned_data(cleaned_data, CLEANED_DATA_PATH)

        print_stats(exclude_stats)

    except Exception as e:
        print(f"\n❌ 数据清洗失败：{str(e)}")