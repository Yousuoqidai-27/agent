# 运行命令
# uvicorn bert_tiny_router_api:app --host 0.0.0.0 --port 8002

# 测试命令
# curl -X POST "http://localhost:8002/router/predict" \
#      -H "Content-Type: application/json" \
#      -d '{"text": "打开相机功能"}'

# 正常输出（6 分类）
# {"route_type":"skill","confidence":0.95,"all_probs":{"direct":0.01,"retrieval":0.02,"skill":0.95,"clarify":0.01,"recovery":0.005,"reject":0.005}}

# 中断命令
# ctrl + C
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, List

# 加载模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "../models/bert_tiny_router"   # 模型保存目录

tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)
model.to(device)
model.eval()

# 路由标签映射（与训练时一致，6 分类）
ROUTE2ID = {
    "DIRECT": 0,
    "RETRIEVAL": 1,
    "TOOL": 2,
    "CLARIFY": 3,
    "RECOVERY": 4,
    "REJECT": 5,
}
ID2ROUTE = {v: k for k, v in ROUTE2ID.items()}

# 定义输入输出格式
class TextRequest(BaseModel):
    text: str

class RouterResponse(BaseModel):
    route_type: str           # 'direct' | 'retrieval' | 'skill' | 'clarify' | 'recovery' | 'reject'
    confidence: float         # 预测概率
    all_probs: Dict[str, float]  # 所有类别的概率
    label_id: int             # 原始标签 ID

# 预测函数
def predict(text: str) -> Dict:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
        add_special_tokens=True
    )
    # 移动到相同设备
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)   # 计算概率
        pred_label = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_label].item()
        all_probs = probs[0].cpu().tolist()
    
    # 将标签转换为路由类型
    route_label = ID2ROUTE[pred_label]
    route_type = route_label.lower()
    
    # 特殊映射：TOOL → skill（与 agent 系统一致）
    if route_type == "tool":
        route_type = "skill"
    
    # 构建所有类别的概率字典
    prob_dict = {}
    for i, prob in enumerate(all_probs):
        label_name = ID2ROUTE.get(i, f"LABEL_{i}")
        label_name_lower = label_name.lower()
        if label_name_lower == "tool":
            label_name_lower = "skill"
        prob_dict[label_name_lower] = prob
    
    return {
        "route_type": route_type,
        "confidence": confidence,
        "all_probs": prob_dict,
        "label_id": pred_label
    }

# 创建 FastAPI 应用
app = FastAPI(title="BERT_tiny_router_api")

@app.post("/router/predict", response_model=RouterResponse)
async def route_predict(request: TextRequest):
    result = predict(request.text)
    return RouterResponse(**result)
