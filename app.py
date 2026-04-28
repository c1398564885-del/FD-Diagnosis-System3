import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ==========================================
# 1. 页面配置与基础信息
# ==========================================
st.set_page_config(page_title="FD 穴位敏化辅助诊断系统", page_icon="🩺", layout="wide")

st.title("🩺 功能性消化不良 (FD) 临床辅助诊断系统")
st.markdown("基于多模态穴位敏化数据和SVM算法")

# 加载模型
@st.cache_resource
def load_models():
    # 请确保这两个文件与 app.py 在同一目录下
    scaler = joblib.load("fd_robust_scaler.pkl")
    model = joblib.load("fd_svm_model.pkl")
    return scaler, model

try:
    scaler, model = load_models()
except Exception as e:
    st.error("未能找到模型文件，请确保 'fd_robust_scaler.pkl' 和 'fd_svm_model.pkl' 存在于当前目录。")
    st.stop()

# ==========================================
# 2. 临床原始数据录入区
# ==========================================
st.markdown("---")
st.header("📝 请录入以下穴位指标")

# 分为两个区块：压痛和温度
col_ppt, col_temp = st.columns(2)

with col_ppt:
    st.subheader("🔵 穴位压痛阈值（单位：N）")
    st.info("填入左右侧的具体压痛阈值")
    
    # 压痛双穴
    c1, c2 = st.columns(2)
    with c1:
        gongsun_L = st.number_input("左_公孙 压痛", value=20.0, step=1.0)
        neiguan_L = st.number_input("左_内关 压痛", value=20.0, step=1.0)
        yinling_L = st.number_input("左_阴陵泉 压痛", value=20.0, step=1.0)
    with c2:
        gongsun_R = st.number_input("右_公孙 压痛", value=20.0, step=1.0)
        neiguan_R = st.number_input("右_内关 压痛", value=20.0, step=1.0)
        yinling_R = st.number_input("右_阴陵泉 压痛", value=20.0, step=1.0)
        
    st.markdown("##### 📍 单穴与基础痛阈校正")
    st.info("💡 临床操作：为消除患者耐痛程度个体差异，请测量一个非经非穴对照点的压痛阈值。")
    
    c_single1, c_single2 = st.columns(2)
    with c_single1:
        guanyuan_raw = st.number_input("关元_压痛 (实测值)", value=20.0, step=1.0)
    with c_single2:
        control_ppt = st.number_input(
            "非穴对照点_压痛 (基准值)", 
            value=25.0, 
            step=1.0, 
            help="系统将以该值作为患者的基础痛阈进行校正计算。"
        )

with col_temp:
    st.subheader("🔴 穴位体表温度（单位：℃）")
    st.info("填入左右侧的具体温度")
    
    c3, c4 = st.columns(2)
    with c3:
        tianshu_L = st.number_input("左_天枢 温度", value=36.5, step=0.1)
        zusanli_L = st.number_input("左_足三里 温度", value=34.0, step=0.1)
        sanyin_L = st.number_input("左_三阴交 温度", value=33.5, step=0.1)
        dachang_L = st.number_input("左_大肠俞 温度", value=35.0, step=0.1)
    with c4:
        tianshu_R = st.number_input("右_天枢 温度", value=36.5, step=0.1)
        zusanli_R = st.number_input("右_足三里 温度", value=34.0, step=0.1)
        sanyin_R = st.number_input("右_三阴交 温度", value=33.5, step=0.1)
        dachang_R = st.number_input("右_大肠俞 温度", value=35.0, step=0.1)

# ==========================================
# 3. 核心计算与诊断引擎
# ==========================================
st.markdown("---")
if st.button("🚀 一键推演诊断", use_container_width=True):
    
    with st.spinner('系统正在进行特征工程与模型推演...'):
        
        # 按照 R 语言逻辑计算衍生特征 (1e-6 防止分母为0)
        eps = 1e-6
        
        # 1. 计算温度均值
        tianshu_temp = (tianshu_L + tianshu_R) / 2.0
        zusanli_temp = (zusanli_L + zusanli_R) / 2.0
        sanyin_temp = (sanyin_L + sanyin_R) / 2.0
        dachang_temp = (dachang_L + dachang_R) / 2.0
        
        # 2. 计算压痛失衡率 (%)
        gongsun_imb = abs(gongsun_L - gongsun_R) / ((gongsun_L + gongsun_R) / 2.0 + eps) * 100
        neiguan_imb = abs(neiguan_L - neiguan_R) / ((neiguan_L + neiguan_R) / 2.0 + eps) * 100
        yinling_imb = abs(yinling_L - yinling_R) / ((yinling_L + yinling_R) / 2.0 + eps) * 100
        
        # 3. 计算压痛校正值 (使用非穴位对照点代替全局均值)
        guanyuan_adj = guanyuan_raw / (control_ppt + eps)
        
        # 构建 DataFrame (严格按照模型训练时的列名与顺序)
        feature_names = [
            '关元_压痛校正', '天枢_温度', '足三里_温度', '三阴交_温度', 
            '大肠俞_温度', '公孙_压痛失衡', '内关_压痛失衡', '阴陵泉_压痛失衡'
        ]
        
        input_df = pd.DataFrame([[
            guanyuan_adj, tianshu_temp, zusanli_temp, sanyin_temp,
            dachang_temp, gongsun_imb, neiguan_imb, yinling_imb
        ]], columns=feature_names)
        
        # 缩放数据并预测
        input_scaled = scaler.transform(input_df)
        prob = model.predict_proba(input_scaled)[0][1]
        
        # ==========================================
        # 4. 诊断结果可视化展示
        # ==========================================
        st.header("📊 智能诊断报告")
        
        # 展示计算后的核心特征值供医生参考
        with st.expander("查看系统自动转换的机器学习特征 (点击展开)"):
            st.dataframe(input_df.style.format("{:.3f}"))
            
        col_res1, col_res2 = st.columns([1, 2])
        
        with col_res1:
            st.metric(label="FD 患病预测概率", value=f"{prob*100:.1f}%")
            
        with col_res2:
            if prob > 0.5:
                st.error("⚠️ **高风险预警**：根据穴位敏化特征，模型判定该患者极可能患有 **功能性消化不良 (FD)**。")
                st.markdown("> **关键驱动因素解析**：请重点关注 **公孙** 与 **内关** 的左右压痛失衡情况。当这两处出现显著敏化失衡时，模型强烈倾向于致病诊断。")
            else:
                st.success("✅ **低风险评估**：根据穴位敏化特征，模型判定该患者当前状态健康。")
                st.markdown("> **保护性因素解析**：当前核心穴位（如内关、公孙）的物理状态维持在良好平衡，躯干温度处于正常生理区间，未见典型敏化表型。")