# 运行命令
# uvicorn bert_api:app --host 0.0.0.0 --port 8001

# 测试命令
# curl -X POST "http://localhost:8001/bert/predict" \
#      -H "Content-Type: application/json" \
#      -d '{"text": "导航到民乐澜庭"}'

# 正常输出
# {"predictions":[{"label":1,"confidence":0.9999802112579346},{"label":3,"confidence":4.770159648614936e-6},{"label":346,"confidence":1.0420592388982186e-6},{"label":102,"confidence":7.876963650232938e-7},{"label":389,"confidence":6.827854122093413e-7}]}

# 中断命令
# ctrl + C
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

# 配置
MODEL_PATH = "../models/saved/bert_base_chinese"
NUM_LABELS = 439
MAX_LEN = 128
TOP_K = 5                     # 返回前 K 个预测
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 载模型和分词器
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH, num_labels=NUM_LABELS)
model.to(device)
model.eval()

# 定义输入输出格式
class TextRequest(BaseModel):
    text: str

class PredictionItem(BaseModel):
    label: int
    confidence: float

class PredictionResponse(BaseModel):
    predictions: List[PredictionItem]   # 返回 top-k 列表

# 预测函数
def predict_topk(text: str, k: int = TOP_K):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        add_special_tokens=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).squeeze(0)  # shape: (num_labels,)
        # 取 top k 的值和索引
        topk_probs, topk_indices = torch.topk(probs, k)
        # 转换为列表
        results = [
            {"label": idx.item(), "confidence": prob.item()}
            for idx, prob in zip(topk_indices, topk_probs)
        ]
    return results

# 创建 FastAPI 应用
app = FastAPI(title="bert_api")

@app.post("/bert/predict", response_model=PredictionResponse)
async def classify(request: TextRequest):
    results = predict_topk(request.text)
    return PredictionResponse(predictions=results)