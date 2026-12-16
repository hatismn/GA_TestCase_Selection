"""Interactive Streamlit Web Demo for GA-based Test Case Selection (DEAP 1.4.3)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.baselines import run_full_suite, run_greedy, run_random
from src.config import FIGURES_DIR, GAConfig, SIR_PROGRAMS, TABLES_DIR
from src.data_loader import load_dataset
from src.ga_solver import run_ga

st.set_page_config(
    page_title="GA Test Case Selection — SIR Benchmark Demo",
    page_icon="🧬",
    layout="wide",
)


@st.cache_resource
def get_dataset(program: str):
    return load_dataset(program)


def main() -> None:
    st.title("🧬 Lựa chọn bộ ca kiểm thử phần mềm bằng Giải thuật Di truyền (DEAP 1.4.3)")
    st.caption(
        "Đồ án môn Tính toán thông minh | Chuẩn lý thuyết: Engelbrecht (2nd ed.) & Yoo & Harman (2012) | Benchmark: SIR"
    )

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Cấu hình thực nghiệm")
        program = st.selectbox(
            "Bộ dữ liệu benchmark (SIR)",
            options=list(SIR_PROGRAMS),
            index=1,  # Default to 'sed' (very clear GA advantage)
            help="4 chương trình C kinh điển từ Software-artifact Infrastructure Repository (SIR).",
        )
        dataset = get_dataset(program)

        st.markdown(
            f"**Thông tin `{program}`:**  \n"
            f"- Số ca kiểm thử ($N$): `{dataset.n_tests}`  \n"
            f"- Tổng câu lệnh phủ ($|U_{{total}}|$): `{dataset.n_statements:,}`  \n"
            f"- Tổng lỗi lịch sử ($|F_{{total}}|$): `{dataset.n_faults}`  \n"
            f"- Tổng chi phí gốc ($T_{{total}}$): `{dataset.total_cost:,.0f}`"
        )

        st.divider()
        budget_pct = st.slider(
            "Ngân sách thời gian T_max (% tổng thời gian gốc)",
            min_value=10,
            max_value=90,
            value=20,
            step=5,
        )
        w_cov = st.slider(
            "Trọng số độ phủ mã nguồn (w₁)",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
        )
        w_fault = round(1.0 - w_cov, 4)
        st.info(f"Trọng số phát hiện lỗi tự động: **w₂ = 1 - w₁ = {w_fault:.2f}**")

        st.divider()
        st.subheader("Tham số Giải thuật Di truyền (GA)")
        pop_size = st.slider("Kích thước quần thể (N_pop)", 20, 200, 100, step=10)
        n_gen = st.slider("Số thế hệ (N_gen)", 20, 200, 100, step=10)
        cx_prob = st.slider("Xác suất lai ghép (P_c)", 0.1, 1.0, 0.8, step=0.05)
        mut_prob = st.slider("Xác suất đột biến (P_m)", 0.05, 0.8, 0.2, step=0.05)
        tournament_k = st.slider("Tournament size (k)", 2, 7, 3, step=1)
        elitism_size = st.slider("Số cá thể tinh hoa — HallOfFame", 1, 5, 2, step=1)
        seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=0, step=1)

        run_btn = st.button("🚀 Chạy tối ưu hóa", type="primary", use_container_width=True)

    tab_demo, tab_exp, tab_info = st.tabs(
        [
            "🎯 Chạy trực tiếp & So sánh",
            "📊 Kết quả thực nghiệm 30 lần (Outputs)",
            "📖 Tổng quan & Nguồn dữ liệu",
        ]
    )

    with tab_demo:
        t_max = (budget_pct / 100.0) * dataset.total_cost
        st.markdown(
            f"**Mục tiêu hiện tại:** Chọn tập con ca kiểm thử cho **`{program}`** với "
            f"ngân sách $T_{{max}} = {budget_pct}\\%$ (`{t_max:,.0f}` đơn vị chi phí), "
            f"trọng số $w_1 = {w_cov:.2f}$, $w_2 = {w_fault:.2f}$."
        )

        if run_btn:
            cfg = GAConfig(
                pop_size=pop_size,
                n_gen=n_gen,
                cx_prob=cx_prob,
                mut_prob=mut_prob,
                tournament_size=tournament_k,
                elitism_size=elitism_size,
                w_cov=w_cov,
                w_fault=w_fault,
                seed=int(seed),
            )
            with st.spinner("Đang chạy GA (DEAP 1.4.3) và các thuật toán đối chứng..."):
                ga_res = run_ga(dataset, t_max=t_max, config=cfg)
                greedy_res = run_greedy(dataset, t_max=t_max, w_cov=w_cov, w_fault=w_fault)
                random_res = run_random(
                    dataset, t_max=t_max, w_cov=w_cov, w_fault=w_fault, seed=int(seed)
                )
                full_res = run_full_suite(dataset, w_cov=w_cov, w_fault=w_fault)

            st.session_state["last_run"] = {
                "program": program,
                "budget_pct": budget_pct,
                "t_max": t_max,
                "ga": ga_res,
                "greedy": greedy_res,
                "random": random_res,
                "full": full_res,
            }

        if "last_run" not in st.session_state:
            st.info(
                "Nhấn nút **🚀 Chạy tối ưu hóa** ở thanh bên trái để chạy GA (DEAP 1.4.3) "
                "và so sánh trực tiếp với Greedy Heuristic, Random Selection và Full Test Suite."
            )
        else:
            res = st.session_state["last_run"]
            ga_res = res["ga"]
            greedy_res = res["greedy"]
            random_res = res["random"]
            full_res = res["full"]
            m = ga_res.metrics

            # KPI Cards
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric(
                "GA Fitness",
                f"{m.fitness:.4f}",
                delta=f"{(m.fitness - greedy_res.metrics.fitness):+.4f} vs Greedy",
            )
            c2.metric(
                "Độ phủ câu lệnh",
                f"{m.coverage_rate * 100:.2f}%",
                delta=f"{(m.coverage_rate - greedy_res.metrics.coverage_rate) * 100:+.2f}% vs Greedy",
            )
            c3.metric(
                "Phát hiện lỗi",
                f"{m.fault_rate * 100:.2f}%",
                delta=f"{m.detected_faults}/{get_dataset(res['program']).n_faults} lỗi",
            )
            c4.metric(
                "Chi phí sử dụng",
                f"{m.cost_ratio * 100:.2f}%",
                delta=f"Hợp lệ (≤ {res['budget_pct']}%)" if m.is_feasible else "Vượt ngưỡng!",
            )
            c5.metric(
                "Số test đã chọn",
                f"{m.selected_count} / {full_res.metrics.selected_count}",
                delta=f"Chạy trong {ga_res.runtime_sec:.2f}s",
            )

            # Comparison Table
            comp_df = pd.DataFrame(
                [
                    {
                        "Thuật toán": "GA (DEAP 1.4.3)",
                        "Fitness": round(ga_res.metrics.fitness, 4),
                        "Độ phủ (%)": round(ga_res.metrics.coverage_rate * 100, 2),
                        "Bắt lỗi (%)": round(ga_res.metrics.fault_rate * 100, 2),
                        "Chi phí dùng (%)": round(ga_res.metrics.cost_ratio * 100, 2),
                        "Số test chọn": ga_res.metrics.selected_count,
                        "Hợp lệ (≤ T_max)": "✅" if ga_res.metrics.is_feasible else "❌",
                        "Thời gian chạy (s)": round(ga_res.runtime_sec, 4),
                    },
                    {
                        "Thuật toán": "Greedy Heuristic",
                        "Fitness": round(greedy_res.metrics.fitness, 4),
                        "Độ phủ (%)": round(greedy_res.metrics.coverage_rate * 100, 2),
                        "Bắt lỗi (%)": round(greedy_res.metrics.fault_rate * 100, 2),
                        "Chi phí dùng (%)": round(greedy_res.metrics.cost_ratio * 100, 2),
                        "Số test chọn": greedy_res.metrics.selected_count,
                        "Hợp lệ (≤ T_max)": "✅" if greedy_res.metrics.is_feasible else "❌",
                        "Thời gian chạy (s)": round(greedy_res.runtime_sec, 4),
                    },
                    {
                        "Thuật toán": "Random Selection",
                        "Fitness": round(random_res.metrics.fitness, 4),
                        "Độ phủ (%)": round(random_res.metrics.coverage_rate * 100, 2),
                        "Bắt lỗi (%)": round(random_res.metrics.fault_rate * 100, 2),
                        "Chi phí dùng (%)": round(random_res.metrics.cost_ratio * 100, 2),
                        "Số test chọn": random_res.metrics.selected_count,
                        "Hợp lệ (≤ T_max)": "✅" if random_res.metrics.is_feasible else "❌",
                        "Thời gian chạy (s)": round(random_res.runtime_sec, 4),
                    },
                    {
                        "Thuật toán": "Full Test Suite (100%)",
                        "Fitness": round(full_res.metrics.fitness, 4),
                        "Độ phủ (%)": round(full_res.metrics.coverage_rate * 100, 2),
                        "Bắt lỗi (%)": round(full_res.metrics.fault_rate * 100, 2),
                        "Chi phí dùng (%)": 100.0,
                        "Số test chọn": full_res.metrics.selected_count,
                        "Hợp lệ (≤ T_max)": "Mốc 100%",
                        "Thời gian chạy (s)": round(full_res.runtime_sec, 4),
                    },
                ]
            )
            st.subheader("Bảng so sánh trực tiếp")
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # Charts side-by-side
            col_left, col_right = st.columns(2)
            with col_left:
                st.subheader("Đường hội tụ Fitness của GA")
                fig1, ax1 = plt.subplots(figsize=(6.5, 4.0))
                gens = ga_res.history["gen"]
                ax1.plot(gens, ga_res.history["best_fitness"], label="Best Fitness", linewidth=2.2, color="#1f77b4")
                ax1.plot(gens, ga_res.history["avg_fitness"], label="Avg Fitness", linewidth=1.6, linestyle="--", color="#ff7f0e")
                ax1.axhline(greedy_res.metrics.fitness, color="#2ca02c", linestyle=":", linewidth=1.5, label="Greedy Heuristic")
                ax1.set_xlabel("Thế hệ (Generation)")
                ax1.set_ylabel("Fitness")
                ax1.set_ylim(0.0, 1.05)
                ax1.grid(True, linestyle="--", alpha=0.4)
                ax1.legend(loc="lower right")
                fig1.tight_layout()
                st.pyplot(fig1)
                plt.close(fig1)

            with col_right:
                st.subheader("So sánh Độ phủ & Phát hiện lỗi")
                fig2, ax2 = plt.subplots(figsize=(6.5, 4.0))
                algos = ["GA\n(DEAP 1.4.3)", "Greedy\nHeuristic", "Random\nSelection"]
                cov_vals = [
                    ga_res.metrics.coverage_rate * 100,
                    greedy_res.metrics.coverage_rate * 100,
                    random_res.metrics.coverage_rate * 100,
                ]
                fault_vals = [
                    ga_res.metrics.fault_rate * 100,
                    greedy_res.metrics.fault_rate * 100,
                    random_res.metrics.fault_rate * 100,
                ]
                x = np.arange(len(algos))
                w = 0.34
                ax2.bar(x - w / 2, cov_vals, w, label="Độ phủ câu lệnh (%)", color="#1f77b4")
                ax2.bar(x + w / 2, fault_vals, w, label="Phát hiện lỗi (%)", color="#ff7f0e")
                ax2.axhline(100.0, color="#444444", linestyle="--", linewidth=1.2, label="Full Test Suite (100%)")
                ax2.set_xticks(x)
                ax2.set_xticklabels(algos)
                ax2.set_ylabel("Tỷ lệ (%)")
                ax2.set_ylim(0, 112)
                ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
                ax2.legend(loc="lower right")
                fig2.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)

            # Selected test cases table
            st.subheader("Danh sách các ca kiểm thử được GA lựa chọn")
            ds_run = get_dataset(res["program"])
            selected_rows = []
            for idx, bit in enumerate(ga_res.best_individual):
                if bit:
                    selected_rows.append(
                        {
                            "Test ID": ds_run.test_ids[idx],
                            "Chi phí (c_i)": int(ds_run.costs[idx]),
                            "Số câu lệnh phủ (|U_i|)": int(ds_run.cov_counts[idx]),
                            "Số lỗi phát hiện (|F_i|)": int(ds_run.fault_counts[idx]),
                        }
                    )
            sel_df = pd.DataFrame(selected_rows)
            st.dataframe(sel_df, use_container_width=True, height=280)
            st.download_button(
                "⬇️ Tải danh sách test case đã chọn (.csv)",
                data=sel_df.to_csv(index=False).encode("utf-8"),
                file_name=f"selected_tests_{res['program']}_{res['budget_pct']}pct.csv",
                mime="text/csv",
            )

    with tab_exp:
        st.subheader("Kết quả tổng hợp 30 lần chạy độc lập trên 4 bộ dữ liệu SIR")
        summary_csv = TABLES_DIR / "summary_results.csv"
        if summary_csv.exists():
            sum_df = pd.read_csv(summary_csv)
            filter_prog = st.multiselect(
                "Lọc theo chương trình SIR",
                options=list(SIR_PROGRAMS),
                default=list(SIR_PROGRAMS),
            )
            st.dataframe(
                sum_df[sum_df["program"].isin(filter_prog)],
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Biểu đồ tổng quan (300 DPI — sẵn sàng chèn vào Slide)")
            fig_files = [
                ("Đường hội tụ Best Fitness (4 bộ SIR)", FIGURES_DIR / "convergence_all_programs.png"),
                ("So sánh Độ phủ câu lệnh (4 bộ SIR)", FIGURES_DIR / "comparison_coverage_all.png"),
                ("So sánh Tỷ lệ phát hiện lỗi (4 bộ SIR)", FIGURES_DIR / "comparison_fault_all.png"),
                ("So sánh Giá trị Fitness (4 bộ SIR)", FIGURES_DIR / "comparison_fitness_all.png"),
            ]
            for caption, path in fig_files:
                if path.exists():
                    st.image(str(path), caption=caption, use_container_width=True)
        else:
            st.warning(
                "Chưa có dữ liệu thực nghiệm tổng hợp. Hãy chạy `python run_experiments.py` để tạo bảng và biểu đồ."
            )

    with tab_info:
        st.subheader("Mô hình hóa bài toán & Toán tử sửa nghiệm")
        st.markdown(
            """
            - **Nhiễm sắc thể:** Vector nhị phân $X = [x_1, x_2, \\dots, x_N] \\in \\{0, 1\\}^N$, với $x_i = 1$ nếu chọn ca kiểm thử $t_i$.
            - **Hàm thích nghi (Tối đa hóa):**
              $$Fitness(X) = w_1 \\cdot \\frac{\\left|\\bigcup_{x_i=1} U_i\\right|}{|U_{total}|} + w_2 \\cdot \\frac{\\left|\\bigcup_{x_i=1} F_i\\right|}{|F_{total}|}$$
            - **Toán tử sửa nghiệm (Repair Operator):** Kích hoạt ngay sau khởi tạo, lai ghép và đột biến. Nếu $\\sum c_i x_i > T_{max}$, tự động loại dần các ca kiểm thử đang chọn có tỷ lệ hiệu quả/thời gian $r_i = e_i / c_i$ thấp nhất cho đến khi hợp lệ.
            """
        )
        st.subheader(f"Metadata xác thực nguồn dữ liệu `{program}`")
        st.json(dataset.meta)


if __name__ == "__main__":
    main()
