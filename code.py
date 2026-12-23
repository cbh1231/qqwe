from io import BytesIO
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="엑셀 ML 앱", layout="wide")
st.title("엑셀 기반 머신러닝 웹앱")

@st.cache_data
def load_excel(file_bytes: bytes, sheet_name: str | int = 0) -> pd.DataFrame:
    return pd.read_excel(BytesIO(file_bytes), sheet_name=sheet_name, engine="openpyxl")

uploaded = st.file_uploader("엑셀(.xlsx) 파일 업로드", type=["xlsx"])

if uploaded is not None:
    df = load_excel(uploaded.getvalue())
    st.subheader("데이터 미리보기")
    st.dataframe(df.head(20), use_container_width=True)

    tab_train, tab_pred = st.tabs(["1. 모델 학습", "2. 예측 및 다운로드"])

    with tab_train:
        target = st.selectbox("예측할 타깃 컬럼", df.columns)
        candidates = [c for c in df.columns if c != target]
        features = st.multiselect("입력 피처 선택", candidates, default=candidates)

        col1, col2 = st.columns(2)
        test_size = col1.slider("검증 비율", 0.1, 0.4, 0.2, 0.05)
        n_estimators = col2.number_input("트리 개수", 50, 500, 200, 50)

        if st.button("학습 실행", type="primary"):
            data = df[features + [target]].dropna(subset=[target])
            X = pd.get_dummies(data[features], drop_first=True).fillna(0)
            y = data[target]

            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            model = RandomForestRegressor(n_estimators=int(n_estimators), random_state=42, n_jobs=-1)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)

            st.session_state["ml_bundle"] = {
                "model": model,
                "columns": X.columns.tolist(),
                "features": features,
                "target": target,
            }

            m1, m2 = st.columns(2)
            m1.metric("MAE", f"{mean_absolute_error(y_te, preds):.4f}")
            m2.metric("R²", f"{r2_score(y_te, preds):.4f}")

    with tab_pred:
        bundle = st.session_state.get("ml_bundle")
        if bundle is None:
            st.info("먼저 '1. 모델 학습' 탭에서 모델을 학습하세요.")
        else:
            pred_file = st.file_uploader("예측할 엑셀 파일(없으면 원본으로 예측)", type=["xlsx"], key="pred_file")
            target_df = load_excel(pred_file.getvalue()) if pred_file else df.copy()

            X_new = pd.get_dummies(target_df[bundle["features"]], drop_first=True)
            X_new = X_new.reindex(columns=bundle["columns"], fill_value=0)

            result = target_df.copy()
            result["예측값"] = bundle["model"].predict(X_new)
            st.dataframe(result.head(30), use_container_width=True)

            out = BytesIO()
            with pd.ExcelWriter(out, engine="openpyxl") as writer:
                result.to_excel(writer, index=False, sheet_name="predictions")

            st.download_button(
                "예측 결과 엑셀 다운로드",
                data=out.getvalue(),
                file_name="predictions.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
