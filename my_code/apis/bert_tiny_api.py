# 运行命令
# uvicorn bert_tiny_api:app --host 0.0.0.0 --port 8000

# 测试命令
# curl -X POST "http://localhost:8000/bert_tiny/predict" \
#      -H "Content-Type: application/json" \
#      -d '{"text": "收音机关了"}'

# 正常输出
# {"label":1,"confidence":0.9258964657783508}
# 中断命令
# ctrl + C
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from fastapi import FastAPI
from pydantic import BaseModel

# 加载模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "../models/bert_tiny_chinese"   # 模型保存目录

tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)
model.to(device)
model.eval()

# 定义输入输出格式
class TextRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    label: int          # 0 或 1
    confidence: float   # 该类的概率（softmax 后）

# 预测函数
def predict(text: str):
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
    return pred_label, confidence

# 创建 FastAPI 应用
app = FastAPI(title="BERT_tiny_api")

@app.post("/bert_tiny/predict", response_model=PredictionResponse)
async def classify(request: TextRequest):
    label, confidence = predict(request.text)
    return PredictionResponse(label=label, confidence=confidence)