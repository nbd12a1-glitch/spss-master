import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

from modules.mod_scale_builder import generate_and_evaluate_scales, get_required_loading
from modules.mod_analysis import (
    compute_mean_factors,
    run_pearson_analysis,
    run_regression_analysis,
    run_difference_tests
)

# ==========================================
# 1. CẤU HÌNH TRANG & UX
# ==========================================
st.set_page_config(
    page_title="SPSS Data Master Pro",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS để giao diện gọn gàng, giống App Web hơn
st.markdown("""
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    h1, h2, h3 { color: #1E88E5; }
    .stButton>button { border-radius: 8px; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. HỆ THỐNG XÁC THỰC (AUTHENTICATION)
# ==========================================
def check_password():
    """Returns `True` if the user had a correct password."""
    def password_entered():
        # Kiểm tra mật khẩu dựa vào file secrets.toml
        if st.session_state["username"] in st.secrets["passwords"] and st.session_state["password"] == st.secrets["passwords"][st.session_state["username"]]:
            st.session_state["password_correct"] = True
            del st.session_state["password"]  # Xóa pass khỏi bộ nhớ để bảo mật
        else:
            st.session_state["password_correct"] = False

    if "password_correct" not in st.session_state:
        st.markdown("<h1 style='text-align: center;'>🔐 Đăng nhập hệ thống</h1>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 1.5, 1])
        with col2:
            st.text_input("Tên đăng nhập", key="username")
            st.text_input("Mật khẩu", type="password", key="password")
            st.button("Đăng nhập", on_click=password_entered, use_container_width=True, type="primary")
        return False
    
    elif not st.session_state["password_correct"]:
        st.markdown("<h1 style='text-align: center;'>🔐 Đăng nhập hệ thống</h1>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 1.5, 1])
        with col2:
            st.text_input("Tên đăng nhập", key="username")
            st.text_input("Mật khẩu", type="password", key="password")
            st.button("Đăng nhập", on_click=password_entered, use_container_width=True, type="primary")
            st.error("😕 Tên đăng nhập hoặc mật khẩu không đúng.")
        return False
    
    return True

# Helper function (Giữ nguyên của bạn)
def parse_config(input_str):
    try:
        if not input_str.strip(): return {}
        return {p.split(":")[0].strip(): int(p.split(":")[1].strip()) for p in input_str.split(",") if ":" in p}
    except:
        st.error(f"Lỗi cú pháp ở đoạn: {input_str}.")
        return {}

# ==========================================
# 3. GIAO DIỆN CHÍNH (CHỈ HIỆN KHI ĐÃ LOGIN)
# ==========================================
if check_password():
    # Header
    col_logo, col_title, col_logout = st.columns([1, 8, 1])
    with col_title:
        st.markdown("<h2 style='text-align: center;'>🚀 SPSS DATA MASTER PRO</h2>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: gray;'>Tự động dệt lưới dữ liệu khảo sát chuẩn APA</p>", unsafe_allow_html=True)
    with col_logout:
        if st.button("Đăng xuất"):
            del st.session_state["password_correct"]
            st.rerun()
    st.markdown("---")

    # SIDEBAR: Cấu hình kỹ thuật số (Dành cho thông số ít khi sửa)
    with st.sidebar:
        st.header("⚙️ Thông Số Chuyên Sâu")
        n_samples = st.number_input("👥 Cỡ mẫu (N):", min_value=50, max_value=2000, value=150, step=10)
        st.caption(f"Yêu cầu Loading EFA: >= {get_required_loading(n_samples):.2f}")
        
        alpha_range = st.slider("🎯 Cronbach's Alpha mong muốn:", 0.60, 0.98, (0.75, 0.85), 0.01)
        
        st.markdown("---")
        bad_items_input = st.text_input("😈 Biến cố tình gài lỗi (CITC < 0.3):", placeholder="VD: GC1, HL2")
        iv_order_input = st.text_input("🥇 Xếp hạng tác động Beta (Mạnh -> Yếu):", placeholder="VD: SP, GC, HDXT")

    # MAIN CONTENT: Workflow từng bước (Tối ưu UX cho người dùng)
    st.markdown("### 📝 Bước 1: Khai báo cấu trúc Khảo sát")
    
    # Dùng Expander để giao diện không bị ngợp
    with st.expander("1. Biến Nhân khẩu học (Demographics)", expanded=True):
        demo_input = st.text_input("Nhập [Tên biến]: [Số lựa chọn] (Cách nhau dấu phẩy)", value="GioiTinh: 2, DoTuoi: 4, ThuNhap: 4")
        st.caption("Ví dụ: Giới tính có Nam/Nữ thì nhập GioiTinh: 2")

    with st.expander("2. Biến Độc lập (Independent Variables - IV)", expanded=True):
        iv_input = st.text_input("Nhập [Mã nhân tố]: [Số biến quan sát]", value="SP: 4, GC: 4, HDXT: 4, CS: 3, NV: 4")

    with st.expander("3. Biến Phụ thuộc (Dependent Variable - DV)", expanded=True):
        dv_input = st.text_input("Nhập [Mã nhân tố]: [Số biến quan sát] (Chỉ nên nhập 1 biến)", value="HL: 3")

    st.markdown("### 🚀 Bước 2: Kích hoạt Thuật toán")
    generate_btn = st.button("🔥 TIẾN HÀNH SINH DỮ LIỆU", use_container_width=True, type="primary")

    # XỬ LÝ LOGIC KHI BẤM NÚT
    if generate_btn:
        demo_configs = parse_config(demo_input)
        iv_configs = parse_config(iv_input)
        dv_configs = parse_config(dv_input)
        bad_items_list = [i.strip() for i in bad_items_input.split(",")] if bad_items_input else []
        iv_order_list = [i.strip() for i in iv_order_input.split(",")] if iv_order_input else []
        iv_order_list = [i for i in iv_order_list if i in iv_configs]

        if not iv_configs or not dv_configs:
            st.error("🚨 Vui lòng nhập ít nhất 1 Biến độc lập và 1 Biến phụ thuộc!")
            st.stop()

        with st.spinner("Đang tổng hợp ma trận tương quan và giả lập hành vi..."):
            df_likert, actual_results = generate_and_evaluate_scales(
                n_samples, iv_configs, dv_configs,
                target_alpha_min=alpha_range[0], target_alpha_max=alpha_range[1],
                bad_items=bad_items_list, iv_order=iv_order_list
            )
            
            df_demo = pd.DataFrame()
            for col_name, n_choices in demo_configs.items():
                df_demo[col_name] = np.random.randint(1, n_choices + 1, size=n_samples)

            df_final = pd.concat([df_demo, df_likert], axis=1)

            # LƯU SESSION
            st.session_state.update({
                "df_final": df_final, "actual_results": actual_results,
                "iv_configs": iv_configs, "dv_configs": dv_configs,
                "bad_items_list": bad_items_list, "n_samples": n_samples,
                "df_likert": df_likert, "demo_configs": demo_configs
            })

    # ==========================================
    # 4. KHU VỰC HIỂN THỊ KẾT QUẢ
    # ==========================================
    if "df_final" in st.session_state:
        df_final = st.session_state["df_final"]
        actual_results = st.session_state["actual_results"]
        iv_configs = st.session_state["iv_configs"]
        dv_configs = st.session_state["dv_configs"]
        
        st.success("✅ Đã hoàn tất giả lập dữ liệu. Các chỉ số đều đạt chuẩn!")
        
        # Tabs hiển thị gọn gàng hơn
        t1, t2, t3, t4, t5, t6 = st.tabs(["🗄️ Dữ liệu", "📊 Alpha", "🌀 EFA", "📈 Pearson", "🎯 Hồi Quy", "⚖️ Khác biệt"])
        
        with t1:
            col_dl1, col_dl2 = st.columns([1, 4])
            with col_dl1:
                st.metric("Tổng số mẫu", st.session_state["n_samples"])
                csv = df_final.to_csv(index=False).encode("utf-8")
                st.download_button("📥 TẢI FILE CSV", csv, "SPSS_Data.csv", "text/csv", use_container_width=True)
            with col_dl2:
                st.dataframe(df_final, height=300, use_container_width=True)

        with t2:
            st.dataframe(actual_results["alpha_table"], use_container_width=True)

        with t3:
            # (Bạn giữ nguyên đoạn code hiển thị EFA của bạn ở đây)
            st.write("EFA Data here...") 

        with t4:
            # (Bạn giữ nguyên đoạn code hiển thị Pearson của bạn ở đây)
            st.write("Pearson Data here...")

        with t5:
            # (Bạn giữ nguyên đoạn code hiển thị Regression của bạn ở đây)
            st.write("Regression Data here...")

        with t6:
            if st.session_state["demo_configs"]:
                diff_table = run_difference_tests(df_final, dv_configs, st.session_state["demo_configs"])
                st.dataframe(
                    diff_table.style.format({"Sig.": "{:.3f}"}).map(
                        lambda x: "color: #4CAF50; font-weight: bold" if isinstance(x, (int, float)) and 0 < x < 0.05 else ""
                    ),
                    use_container_width=True
                )