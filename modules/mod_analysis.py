import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import scipy.stats as stats

def compute_mean_factors(df, full_config, bad_items):
    """Tính trung bình cộng các biến quan sát hợp lệ để tạo Biến đại diện"""
    df_factors = pd.DataFrame()
    if bad_items is None: bad_items = []
    
    for construct, n_items in full_config.items():
        items = [f"{construct}{i}" for i in range(1, n_items + 1)]
        valid_items = [item for item in items if item not in bad_items]
        if valid_items:
            df_factors[construct] = df[valid_items].mean(axis=1)
            
    return df_factors

def run_pearson_analysis(df_factors):
    """Chạy phân tích tương quan Pearson"""
    cols = df_factors.columns
    corr_matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)
    sig_matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)
    
    for col1 in cols:
        for col2 in cols:
            r, p = pearsonr(df_factors[col1], df_factors[col2])
            corr_matrix.loc[col1, col2] = round(r, 3)
            if col1 == col2:
                sig_matrix.loc[col1, col2] = np.nan
            elif p < 0.001:
                sig_matrix.loc[col1, col2] = 0.000
            else:
                sig_matrix.loc[col1, col2] = round(p, 3)
                
    return corr_matrix, sig_matrix

def run_regression_analysis(df_factors, iv_list, dv_name):
    """Chạy Hồi quy tuyến tính đa biến y hệt thuật toán của SPSS"""
    X = df_factors[iv_list]
    y = df_factors[dv_name]
    X_with_const = sm.add_constant(X) # Thêm hằng số (Intercept)
    
    model = sm.OLS(y, X_with_const).fit()
    
    # 1. Bảng Model Summary
    from statsmodels.stats.stattools import durbin_watson
    dw = durbin_watson(model.resid)
    model_summary = pd.DataFrame({
        "R": [round(np.sqrt(model.rsquared), 3)],
        "R Square": [round(model.rsquared, 3)],
        "Adjusted R Square": [round(model.rsquared_adj, 3)],
        "Std. Error of the Estimate": [round(np.sqrt(model.mse_resid), 5)],
        "Durbin-Watson": [round(dw, 3)]
    })
    
    # 2. Bảng ANOVA
    anova_table = pd.DataFrame({
        "Model": ["Regression", "Residual", "Total"],
        "Sum of Squares": [model.ess, model.ssr, model.centered_tss],
        "df": [int(model.df_model), int(model.df_resid), int(model.df_model + model.df_resid)],
        "Mean Square": [model.mse_model, model.mse_resid, np.nan],
        "F": [model.fvalue, np.nan, np.nan],
        "Sig.": [model.f_pvalue, np.nan, np.nan]
    })
    anova_table["Sig."] = anova_table["Sig."].apply(lambda x: "0.000" if x < 0.001 else (round(x, 3) if pd.notnull(x) else ""))
    
    # 3. Bảng Coefficients & VIF
    vif_data = pd.DataFrame()
    vif_data["Variable"] = X_with_const.columns
    vif_data["VIF"] = [variance_inflation_factor(X_with_const.values, i) for i in range(X_with_const.shape[1])]
    vif_data["Tolerance"] = 1 / vif_data["VIF"]
    
    # Tính Standardized Beta
    std_y = y.std()
    std_x = X_with_const.std()
    beta = model.params * (std_x / std_y)
    
    coeff_table = pd.DataFrame({
        "Model": X_with_const.columns,
        "Unstandardized B": model.params.values,
        "Std. Error": model.bse.values,
        "Standardized Beta": beta.values,
        "t": model.tvalues.values,
        "Sig.": model.pvalues.values,
    }).reset_index(drop=True)
    
    coeff_table = pd.merge(coeff_table, vif_data, left_on="Model", right_on="Variable").drop(columns=["Variable"])
    
    # Format lại bảng Coefficients cho giống SPSS
    coeff_table['Model'] = coeff_table['Model'].replace({'const': '(Constant)'})
    coeff_table.loc[coeff_table['Model'] == '(Constant)', ['Standardized Beta', 'VIF', 'Tolerance']] = np.nan
    coeff_table["Sig."] = coeff_table["Sig."].apply(lambda x: "0.000" if x < 0.001 else round(x, 3))
    
    # 4. Trích xuất phần dư để vẽ biểu đồ
    residuals = model.resid
    std_residuals = (residuals - residuals.mean()) / residuals.std()
    predicted = model.fittedvalues
    std_predicted = (predicted - predicted.mean()) / predicted.std()
    
    plots_data = {
        "std_residuals": std_residuals,
        "std_predicted": std_predicted
    }
    
    return model_summary, anova_table, coeff_table, plots_data
def run_difference_tests(df_final, dv_configs, demo_configs):
    """
    Tự động chạy T-Test (2 nhóm) hoặc ANOVA (>2 nhóm)
    """
    # 1. Tính điểm trung bình của biến phụ thuộc
    dv_name = list(dv_configs.keys())[0]
    dv_cols = [f"{dv_name}{i}" for i in range(1, dv_configs[dv_name] + 1)]
    dv_mean_scores = df_final[dv_cols].mean(axis=1)
    
    results_diff = []
    
    # 2. Duyệt qua từng biến nhân khẩu học
    for demo_name, n_choices in demo_configs.items():
        unique_groups = sorted(df_final[demo_name].dropna().unique())
        n_groups = len(unique_groups)
        
        if n_groups < 2:
            continue
            
        # Tách dữ liệu thành từng mảng theo nhóm
        groups_data = [dv_mean_scores[df_final[demo_name] == group] for group in unique_groups]
        
        if n_groups == 2:
            # Chạy T-Test
            test_type = "Independent T-Test"
            stat_levene, p_levene = stats.levene(*groups_data)
            equal_var = True if p_levene > 0.05 else False
            stat_val, p_val = stats.ttest_ind(groups_data[0], groups_data[1], equal_var=equal_var)
            
        else:
            # Chạy One-way ANOVA
            test_type = "One-way ANOVA"
            stat_val, p_val = stats.f_oneway(*groups_data)
            
        results_diff.append({
            "Biến Nhân khẩu học": demo_name,
            "Số nhóm": n_groups,
            "Loại kiểm định": test_type,
            "Giá trị (t / F)": round(stat_val, 3),
            "Sig.": p_val, # Giữ nguyên chưa làm tròn để style format sau
            "Kết luận": "Có sự khác biệt" if p_val < 0.05 else "Không có sự khác biệt"
        })
        
    return pd.DataFrame(results_diff)