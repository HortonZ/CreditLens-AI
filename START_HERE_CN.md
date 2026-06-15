# CreditLens AI 本地运行说明

这个文件给小组成员快速上手用。

## 这是什么项目

CreditLens AI 是一个可解释贷款违约风险筛查系统。用户输入申请人的收入、负债收入比、信用额度使用率、逾期次数、贷款金额等信息后，系统会用两个机器学习模型预测违约概率：

- Logistic Regression
- Random Forest

系统会输出平均违约概率、风险等级、两个模型的分歧程度，以及最主要的风险影响因素。

## 最简单运行方式

双击：

```text
run_app_windows.bat
```

脚本会自动创建虚拟环境、安装依赖、训练模型并打开网页。

## 手动运行方式

如果你想手动运行：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\train_models.py
streamlit run app.py
```

然后打开：

```text
http://localhost:8501
```

## 作业注意事项

- 这个版本已经可以作为 prototype 演示。
- 数据是 synthetic data，报告和视频里必须诚实说明不能用于真实银行放贷。
- 最终提交还需要 GitHub URL、PDF 报告、5-7 分钟视频和三人 contribution statement。
- 如果使用 Codex 或 ChatGPT 辅助写代码，必须在 AI tool disclosure 里说明。
