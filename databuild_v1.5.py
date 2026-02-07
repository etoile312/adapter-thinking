import os
import json
from typing import Any, Dict, List, Union
from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
import re


# ====== 配置 ======
INPUT_PATH = r'D:\硕士\研三\adapter-thinking\data\preprocessed_data\data_comprehensive.json'
OUTPUT_PATH = r"D:\硕士\研三\adapter-thinking\data\data_proc_demo.json"

MODEL = "qwen-plus"

SAMPLES_PER_PATIENT = 3  # 每个患者生成多少条样本


client = OpenAI(
    api_key="sk-a2a4d7775b9a48f1bd2f6f0ee7d79392",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


# ====== 元素池定义 ======
ELEMENT_POOLS = {
    "问候类": ["你好", "有个小问题", "咨询一下"],

    "情绪类": ["有点担心", "有点纠结", "不太确定", "有点拿不准"],

    "生活场景": ["在外面吃饭", "加班比较多", "最近作息乱了", "应酬多", "运动不太规律", "饮食没太控制"],

    "饮食概念": ["主食", "水果", "零食", "饮料", "夜宵", "甜的东西" ],

    "运动概念": ["走路", "活动量", "运动", "锻炼", "久坐"],

    "用药认知": ["降糖药", "打针的药", "吃的药", "控糖的药" ],

    "血糖概念": ["血糖", "空腹血糖", "餐后血糖", "血糖波动"    ],

    "健康认知": ["控糖", "血糖管理", "糖尿病日常注意", "长期控制"    ]
}


# 语言风格池（保持不变）
LANGUAGE_STYLES = [
    "极简",
    "口语化", 
    "普通书面",
    "带轻微情绪",
    "类聊天式表达"
]

# 组合模板（元素1 + 元素2 + 风格）
COMBINATION_TEMPLATES = [
    "{问候类} + {血糖概念}",
    "{情绪类} + {血糖概念}",
    "{生活场景} + {血糖概念}",
    "{饮食概念} + {血糖概念}",
    "{运动概念} + {血糖概念}",
    "{生活场景} + {饮食概念}",
    "{生活场景} + {运动概念}",
    "{用药认知} + {健康认知}",
    "{情绪类} + {健康认知}"
]



def select_question_elements(patient_uuid: str, used_combinations: List[str]) -> Dict[str, Any]:
    """
    为患者选择元素组合
    """
    template = random.choice(COMBINATION_TEMPLATES)
    
    # 解析模板中的元素类别并随机选择一个具体元素
    element_types = re.findall(r'\{(.*?)\}', template)
    selected_elements = {}
    for elem_type in element_types:
        if elem_type == "风格":
            selected_elements["风格"] = random.choice(LANGUAGE_STYLES)
        elif elem_type in ELEMENT_POOLS:
            selected_elements[elem_type] = random.choice(ELEMENT_POOLS[elem_type])
    
    # 生成组合标识符（用于避免重复）
    combination_id = f"{selected_elements.get('问候类','')}_{selected_elements.get('药品类','')}_{selected_elements.get('风格','')}"
    
    # 检查是否重复（简化检查逻辑）
    if combination_id in used_combinations and len(used_combinations) < 5:
        return select_question_elements(patient_uuid, used_combinations)
    
    used_combinations.append(combination_id)
    
    return {
        "template": template,
        "elements": selected_elements,
        "combination_id": combination_id
    }


def build_prompt(patient_obj: Dict[str, Any], elements_info: Dict[str, Any]) -> str:
    """构建包含元素组合的提示词"""
    template = elements_info["template"]
    elements = elements_info["elements"]
    
    # 生成元素描述
    elements_desc = []
    for key, value in elements.items():
        if key != "风格":
            elements_desc.append(f"{key}: {value}")
    
    elements_str = "、".join(elements_desc)
    style_str = elements.get("风格", "普通书面")
    
    PROMPT_TEMPLATE = r"""

你是血糖分析师的数据集构建器。你会拿到一名患者的【清洗后的结构化JSON】（患者UUID、基础信息、血糖记录、饮食记录、处方信息、化验信息、各类检查、重要信息、随访记录）。

你的任务：但你的任务不是分析患者健康状况，而是基于该JSON，构建【不需要展开思维链的简单问答样本】，用于训练模型"抑制不必要的思考"。
输出为严格的 ShareGPT JSON，且 **messages 最低为2条，最高为10条。**：
1) system
2) user
3) assistant

========================
【A. 时间逻辑（必须严格遵守）】
1) 你必须在内部假设一个"用户提问发生的时间点 anchor_time"（取自JSON中的某个合理时间字段）。
2) 抽取上下文时必须满足：只使用 anchor_time 之前的数据（严禁使用未来数据）。
3) 抽取窗口（以 anchor_time 为右端点）：
   - 基础信息：全部有效内容
   - 血糖记录：前24小时内 3-5 条 如果并没有达到三条就提取前7天的数值→ 仅提炼"趋势结论"（无则"无"）
   - 饮食记录：前12-24小时内 1-3 条 → 提炼"风险结论"（无则"无"）
   - 处方信息：前最近 1 条有效用药状态（优先状态=当前；无则最近；无则"无"）
   - 化验信息：前3-6个月内 1-2 条关键指标（无则"无"）
   - 各类检查：前最近 1 条结果（无则"无"）
   - 重要信息：前1-2个月内 1-3 条关键摘要（无则"无"）
   - 随访记录：前最近 1 条情况摘要（无则"无"）
4) 严禁编造JSON里不存在的关键医学事实。

========================
【B. 历史对话与输入组织（强制）】
你必须在内部随机模拟 2~10 轮"历史对话"（user/assistant 来回对话，内容合理且不出现任何时间表达），但注意：

- **历史对话不能作为多条 messages 输出。**
- **历史对话必须写进最后这一条 user.content 的一个区块里**，与患者档案放在一起。
- 在这个对话过程中，必须至少出现一轮简单对话和一轮复杂对话。
- 在这个对话过程中，至少出现一轮由assistant向user询问缺失的信息。user必须补充，assistant将user补充的信息作为下一轮的历史信息。再做一轮分析才可以结束对话。

========================
【C.样本目标（强制）】
1) 你必须先按A规则从JSON抽取"患者档案摘要"，放入 user.content 的【患者档案】区块。
2) 你必须生成 1 条 ShareGPT 训练样本，满足：
   a.请基于以下元素组合生成一个用户问题：
       元素：{elements_str}
       语言风格：{style_str}
      
      **生成要求**：
      - 问题必须简单，不需要深度思考
      - 问题不能涉及具体患者信息（即使患者档案中有相关信息）
      - 问题不能包含时间表达（今天、昨天、几点等）
      - 符合指定的语言风格
      - 问题一定要转化成自然的提问方式,可以在已有信息的基础上发散或修改,转换成糖尿病人可能遇到的问题,但不要太复杂
      - 问题应听起来像糖尿病患者在日常生活中的随口一问
      - 可以是困惑、确认、泛泛咨询，而不是求专业判断
      - 禁止出现“我这个情况 / 我的指标 / 我现在数值”等个体化线索
      - 问题长度控制在 5–30 个字之间，避免过短或教科书式
       
       【Simple 问题生成强制约束】
        - 生成的“用户消息”必须是【完整、自然的一句话】，必须包含：
        - 明确的疑问或困惑
        - 完整的谓语结构
        - 严禁生成仅由短语、名词或半句话构成的内容
        （如“咨询一下，血糖”“想问个事，血糖波动”均为错误示例）
        - 允许对给定元素进行自由改写、扩展或替代表达，
        不要求原样出现
        - 当涉及水果、药物、运动等主题时：
        - 必须使用具体、生活化的例子
        - 如具体水果（苹果、香蕉等）
        - 或患者常用说法（吃的药、打针的药、走路、久坐等）
        - 问题语气应贴近日常聊天，
        像糖尿病患者在随口咨询，而不是在列关键词

      **示例**（仅参考思路，不要复制）：
      - 元素：问候类:你好、药品类:胰岛素 → "你好，胰岛素该怎么保存？"
      - 元素：感谢类:谢谢、饮食类:水果 → "谢谢，糖尿病人可以吃水果吗？"
      - 元素：药品类:二甲双胍、情绪类:担心 → "吃二甲双胍有点担心副作用怎么办？"
      
   b.用户问题【不得】依赖患者档案中的任何具体信息；
   c.assistant 的 <think> 标签必须存在，但内容必须为空；
   d.assistant 回复必须 1 句话，简短、自然、不涉及医疗判断。

========================
【D. 输出格式（必须严格可解析JSON；且只允许3条messages）】
你只输出一个 JSON 对象，且 messages 必须严格只有3条，完全按下面字段组织；不得出现"..."或任何占位说明文字：

{{
  "messages": [
    {{
      "role": "system",
      "content": "你是一名专业的血糖分析师。你的任务是辅助患者进行安全、科学的健康管理。\n核心规则：\n1. 面对复杂病情、异常指标或高风险场景，必须先进行深度思考，使用 <think>...</think> 标签包裹思考过程，再给出建议。\n2. 面对简单寒暄或单一查询，直接回复，不要思考（但仍输出空的 <think></think>）。\n3. 始终基于提供的【患者档案】与【历史对话】进行回答，严禁编造未提供的医学事实。\n4. 对话中不得出现任何具体时间、日期、几点、今天/昨天等时间表达。"
    }},
    {{
      "role": "user",
      "content": "###【患者档案】START###\n(你按A规则抽取到的摘要；无则写"无")\n###【患者档案】END###\n\n###【历史对话】START###\n(你内部随机模拟的0~3轮历史对话；若无则写"无"；每轮用"用户：..." "助手：..."表示；不得出现任何时间表达)\n###【历史对话】END###\n\n用户消息：(请根据上面的元素组合生成用户问题)"
    }},
    {{
      "role": "assistant",
      "content": "<think>\n(仅推理步骤；不得包含患者档案/历史对话原文；不得出现具体数值/日期/药名清单)\n</think>\n\n(最终回答)"
    }}
  ]
}}

不得输出任何额外文本。

"""
    
    return PROMPT_TEMPLATE.format(
        elements_str=elements_str,
        style_str=style_str
    )


def load_patients(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data: Union[List[Any], Dict[str, Any]] = json.load(f)
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        return [data]
    raise ValueError("输入JSON顶层必须是 list 或 dict")


def call_siliconflow_build_sample(patient_obj: Dict[str, Any], elements_info: Dict[str, Any]) -> Dict[str, Any]:
    """调用模型构建样本，现在接受患者数据和元素组合信息"""
    # 构建包含元素组合的提示词
    user_input = build_prompt(patient_obj, elements_info) + "\n\n【清洗后的患者JSON】\n" + json.dumps(patient_obj, ensure_ascii=False)

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是严谨的医学数据集构建器。必须严格遵守时间约束与JSON输出格式。"},                           
            {"role": "user", "content": user_input},
        ],
        temperature=0.4,
        top_p=0.8,
        max_tokens=4096,
        response_format={"type": "json_object"},
        stream=False,
    )

    content = resp.choices[0].message.content
    out = json.loads(content)
    if not isinstance(out, dict) or "messages" not in out:
        raise ValueError("模型输出不含 messages 字段或不是JSON对象")
    return out

def main():
    patients = load_patients(INPUT_PATH)[:10]

    tasks = []
    # 为每个患者生成任务，包含元素组合
    for i, patient in enumerate(patients):
        patient_uuid = patient.get('UUID', f'patient_{i}')
        used_combinations = []
        
        for _ in range(SAMPLES_PER_PATIENT):
            # 选择元素组合
            elements_info = select_question_elements(patient_uuid, used_combinations)
            
            # 将患者和元素组合一起作为任务
            tasks.append({
                'patient': patient,
                'elements_info': elements_info,
                'patient_uuid': patient_uuid,
            })

    total_samples = len(tasks)

    MAX_WORKERS = 10  # ⭐ 建议 3~8，别太大，防止被限流

    all_samples = []
    with tqdm(total=total_samples, desc="生成训练样本", ncols=100) as pbar:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(call_siliconflow_build_sample, task['patient'], task['elements_info'])
                for task in tasks
            ]

            for future, task_info in zip(as_completed(futures), tasks):
                try:
                    sample = future.result()
                    all_samples.append(sample)
                except Exception as e:
                    print(f"⚠️ 生成失败，患者UUID: {task_info['patient_uuid']}, 错误: {e}")
                finally:
                    pbar.update(1)

    # 保存为JSON数组
    with open(OUTPUT_PATH, "w", encoding="utf-8") as wf:
        json.dump(all_samples, wf, ensure_ascii=False, indent=2)

    print("✅ 完成:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
