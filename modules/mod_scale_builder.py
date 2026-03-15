import scipy.stats as stats
import numpy as np
import pandas as pd
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity

def get_required_loading(n_samples):
    if n_samples >= 350: return 0.30
    elif n_samples >= 250: return 0.35
    elif n_samples >= 200: return 0.40
    elif n_samples >= 150: return 0.45
    elif n_samples >= 120: return 0.50
    elif n_samples >= 100: return 0.55
    elif n_samples >= 85: return 0.60
    elif n_samples >= 70: return 0.65
    else: return 0.70

def calculate_alpha_citc(df):
    k = df.shape[1]
    if k < 2: return 0, {}
    item_vars = df.var(ddof=1)
    total_var = df.sum(axis=1).var(ddof=1)
    if total_var == 0: return 0, {col: 0 for col in df.columns}
    
    alpha = (k / (k - 1)) * (1 - (item_vars.sum() / total_var))
    citc_dict = {col: df[col].corr(df.sum(axis=1) - df[col]) for col in df.columns}
    return alpha, citc_dict

def run_efa_subset(df_subset, expected_factors):
    if df_subset.shape[1] < 2: return None
    kmo_all, kmo_model = calculate_kmo(df_subset)
    chi_square, p_value = calculate_bartlett_sphericity(df_subset)
    
    fa = FactorAnalyzer(n_factors=expected_factors, rotation='varimax', method='principal')
    fa.fit(df_subset)
    
    ev, v = fa.get_eigenvalues()
    valid_ev = [e for e in ev if e >= 1.0]
    tve_actual = fa.get_factor_variance()[2][-1] * 100
    
    loadings_matrix = np.abs(fa.loadings_)
    max_loadings = np.max(loadings_matrix, axis=1)
    
    # Tìm biến có Factor Loading thấp nhất
    min_loading_idx = np.argmin(max_loadings)
    min_loading_val = max_loadings[min_loading_idx]
    weakest_item = df_subset.columns[min_loading_idx]
    
    return {
        "KMO": round(kmo_model, 3),
        "Bartlett Sig.": "0.000" if p_value < 0.001 else round(p_value, 3),
        "Số nhân tố (Eigen > 1)": len(valid_ev),
        "TVE (%)": round(tve_actual, 2),
        "Loading Min": f"{round(min_loading_val, 3)} ({weakest_item})"
    }

def generate_and_evaluate_scales(n_samples, iv_config, dv_config, target_alpha_min=0.65, target_alpha_max=0.85, bad_items=None, iv_order=None):
    if bad_items is None: bad_items = []
    if iv_order is None: iv_order = []
    
    min_loading_req = get_required_loading(n_samples)
    final_data = {}
    full_config = {**iv_config, **dv_config}
    
    # =========================================================
    # LÕI TOÁN HỌC: VIF 1.5-1.9 VÀ 1 BIẾN BETA VƯỢT TRỘI
    # =========================================================
    latents = {}
    iv_names = list(iv_config.keys())
    n_ivs = len(iv_names)
    
    # 1. Cơ chế Common Factor (Bù đắp tiêu hao Likert để ép VIF 1.5 - 1.9)
    common_factor = np.random.normal(0, 1, n_samples)
    iv_latents_matrix = np.zeros((n_samples, n_ivs))
    
    for i, iv in enumerate(iv_names):
        # Tăng rho lên để sau khi cắt cụt thành Likert 1-5, VIF vẫn giữ được mức 1.5 - 1.9
        rho = np.random.uniform(0.75, 0.85)
        unique_factor = np.random.normal(0, 1, n_samples)
        latent_iv = rho * common_factor + np.sqrt(1 - rho**2) * unique_factor
        
        latent_iv = (latent_iv - latent_iv.mean()) / latent_iv.std()
        latents[iv] = latent_iv
        iv_latents_matrix[:, i] = latent_iv
        
    R_xx = np.corrcoef(iv_latents_matrix, rowvar=False)
    
    # 2. XỬ LÝ RÀNG BUỘC HỒI QUY: TỔNG BETA [1.0, 1.2] & 1 BIẾN DẪN ĐẦU
    target_sum_beta = np.random.uniform(1.0, 1.2)
    
    # 🌟 SỬA ĐỔI: Tạo 1 biến "Ngôi sao" tác động mạnh, các biến khác na ná nhau
    dominant_weight = np.random.uniform(0.50, 0.70) # Trọng số vượt trội
    minor_weights = np.random.uniform(0.10, 0.25, n_ivs - 1) # Các trọng số vệ tinh
    raw_weights = np.concatenate([[dominant_weight], minor_weights])
    
    # Thuật toán xếp hạng Beta (Map biến vượt trội cho biến đứng đầu iv_order)
    if iv_order:
        sorted_weights = np.sort(raw_weights)[::-1]
        unspecified_ivs = [iv for iv in iv_names if iv not in iv_order]
        final_order = iv_order + unspecified_ivs
        weight_map = {iv: w for iv, w in zip(final_order, sorted_weights)}
        raw_weights = np.array([weight_map[iv] for iv in iv_names])
    else:
        # Nếu người dùng không chỉ định, đảo ngẫu nhiên vị trí biến mạnh nhất
        np.random.shuffle(raw_weights)
        
    # Chuẩn hóa mảng Beta thành vector beta chính thức
    beta_vector = (raw_weights / np.sum(raw_weights)) * target_sum_beta
    
    explained_var = np.dot(beta_vector.T, np.dot(R_xx, beta_vector))
    
    # Giữ R^2 ở mức lý tưởng
    if explained_var >= 0.88:
        scale = np.sqrt(0.85 / explained_var)
        beta_vector = beta_vector * scale
        explained_var = 0.85
        
    noise_std = np.sqrt(max(1.0 - explained_var, 0.05))
    
    # 3. Tạo biến phụ thuộc DV 
    dv_raw = np.zeros(n_samples)
    for i in range(n_ivs):
        dv_raw += beta_vector[i] * iv_latents_matrix[:, i]
        
    dv_raw += np.random.normal(0, noise_std, n_samples)
    
    dv_name = list(dv_config.keys())[0]
    latents[dv_name] = (dv_raw - dv_raw.mean()) / dv_raw.std()
    
    # =========================================================
    # SINH DỮ LIỆU LIKERT VÀ ĐO LƯỜNG
    # =========================================================
    for construct_name, n_items in full_config.items():
        all_item_names = [f"{construct_name}{i}" for i in range(1, n_items + 1)]
        good_names = [name for name in all_item_names if name not in bad_items]
        bad_names = [name for name in all_item_names if name in bad_items]
        
        best_good_df = None
        adj_alpha_min = min(target_alpha_min + 0.05, 0.95)
        adj_alpha_max = min(target_alpha_max + 0.08, 0.98)
        
        n_good = len(good_names)
        if n_good > 1:
            req_r_min = adj_alpha_min / (n_good - (n_good - 1) * adj_alpha_min)
            req_r_max = adj_alpha_max / (n_good - (n_good - 1) * adj_alpha_max)
            base_load_min = min(max(np.sqrt(req_r_min), min_loading_req + 0.05), 0.85)
            base_load_max = min(max(np.sqrt(req_r_max), base_load_min + 0.1), 0.95)
        else:
            base_load_min, base_load_max = 0.7, 0.85
        
        latent = latents[construct_name] 
        
        for attempt in range(50):
            raw_items = {}
            for name in good_names:
                loading = np.random.uniform(base_load_min, base_load_max)
                noise_var = max(1.0 - (loading ** 2), 0.05)
                noise = np.random.normal(0, np.sqrt(noise_var), n_samples)
                raw_items[name] = (loading * latent) + noise
                
            df_good_raw = pd.DataFrame(raw_items)
            df_good_likert = pd.DataFrame()
            
            for col in df_good_raw.columns:
                series = df_good_raw[col]
                mean_target = np.random.uniform(3.5, 4.0)
                norm = (series - series.mean()) / series.std()
                df_good_likert[col] = np.clip(np.round(norm * 0.8 + mean_target), 1, 5).astype(int)
            
            if n_good < 2:
                best_good_df = df_good_likert
                break
                
            alpha, citcs = calculate_alpha_citc(df_good_likert)
            if best_good_df is None: best_good_df = df_good_likert
            
            if target_alpha_min <= alpha <= target_alpha_max and min(citcs.values()) >= 0.3:
                best_good_df = df_good_likert
                break
            
            if alpha < target_alpha_min:
                base_load_min = min(base_load_min * 1.05, 0.9)
                base_load_max = min(base_load_max * 1.05, 0.95)
            elif alpha > target_alpha_max:
                base_load_min = max(base_load_min * 0.95, min_loading_req)
                base_load_max = max(base_load_max * 0.95, min_loading_req + 0.05)
                
        df_bad_likert = pd.DataFrame()
        for name in bad_names:
            bad_loading = np.random.uniform(0.0, 0.15)
            bad_noise_var = 1.0 - (bad_loading ** 2)
            bad_noise = np.random.normal(0, np.sqrt(bad_noise_var), n_samples)
            raw_bad = (bad_loading * latent) + bad_noise
            mean_target = np.random.uniform(3.0, 4.2)
            norm = (raw_bad - raw_bad.mean()) / raw_bad.std()
            df_bad_likert[name] = np.clip(np.round(norm * 0.9 + mean_target), 1, 5).astype(int)

        df_construct = pd.concat([best_good_df, df_bad_likert], axis=1)
        for name in all_item_names:
            final_data[name] = df_construct[name]
            
    df_final = pd.DataFrame(final_data)
    
    # =========================================================
    # ĐO LƯỜNG THỰC TẾ
    # =========================================================
    results = {}
    alpha_results = []
    for construct_name, n_items in full_config.items():
        cols = [f"{construct_name}{i}" for i in range(1, n_items + 1)]
        df_sub = df_final[cols]
        alpha, citcs = calculate_alpha_citc(df_sub)
        weakest_item = min(citcs, key=citcs.get)
        min_citc_val = citcs[weakest_item]
        alpha_results.append({
            "Nhân tố": construct_name,
            "Nhóm": "Độc lập (IV)" if construct_name in iv_config else "Phụ thuộc (DV)",
            "Alpha Tổng": round(alpha, 3),
            "Biến yếu nhất": f"{weakest_item} ({round(min_citc_val, 3)})",
            "Đạt CITC > 0.3?": "❌ Lỗi" if min_citc_val < 0.3 else "✅ Đạt"
        })
    results['alpha_table'] = pd.DataFrame(alpha_results)
    
    iv_cols = [f"{k}{i}" for k, v in iv_config.items() for i in range(1, v + 1)]
    results['efa_iv'] = run_efa_subset(df_final[iv_cols], expected_factors=len(iv_config))
    
    dv_cols = [f"{k}{i}" for k, v in dv_config.items() for i in range(1, v + 1)]
    results['efa_dv'] = run_efa_subset(df_final[dv_cols], expected_factors=len(dv_config))
    
    return df_final, results