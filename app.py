import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Bacitul | Analisis Penjualan",
    page_icon="🍜",
    layout="wide"
)

st.title("🍜 Dashboard Analisis Data Bacitul")
st.caption("Analisis penjualan dan prediksi omzet harian menggunakan pendekatan CRISP-DM")

# -------------------- HELPER --------------------
def rupiah(value):
    return f"Rp {value:,.0f}".replace(",", ".")

def load_csv(uploaded_file, required_columns, label):
    if uploaded_file is None:
        return None
    try:
        data = pd.read_csv(uploaded_file)
        missing = [c for c in required_columns if c not in data.columns]
        if missing:
            st.error(f"Kolom pada {label} tidak lengkap: {', '.join(missing)}")
            return None
        return data
    except Exception as e:
        st.error(f"Gagal membaca {label}: {e}")
        return None

def prepare_data(header_raw, detail_raw):
    header = header_raw.copy()
    detail = detail_raw.copy()

    header["tanggal_order"] = pd.to_datetime(header["tanggal_order"], errors="coerce")
    header["jam_order"] = pd.to_timedelta(header["jam_order"].astype(str), errors="coerce")
    header["total_bayar_transaksi"] = pd.to_numeric(
        header["total_bayar_transaksi"], errors="coerce"
    )
    detail["quantity_produk"] = pd.to_numeric(detail["quantity_produk"], errors="coerce")
    detail["quantity_topping"] = pd.to_numeric(detail["quantity_topping"], errors="coerce")
    detail["total_harga_item"] = pd.to_numeric(detail["total_harga_item"], errors="coerce")

    header = header.dropna(subset=[
        "id_transaksi", "tanggal_order", "total_bayar_transaksi"
    ])
    detail = detail.dropna(subset=["id_transaksi", "nama_produk", "total_harga_item"])

    # Satu baris per transaksi pada tabel header
    header = header.drop_duplicates(subset=["id_transaksi"], keep="last")

    # Feature temporal di level transaksi
    header["jam"] = header["jam_order"].dt.components["hours"]
    header["hari"] = header["tanggal_order"].dt.day_name()
    header["hari_dalam_minggu"] = header["tanggal_order"].dt.dayofweek
    header["adalah_weekend"] = (header["hari_dalam_minggu"] >= 5).astype(int)
    header["bulan"] = header["tanggal_order"].dt.month

    merged = header.merge(detail, on="id_transaksi", how="inner")
    return header, detail, merged

def build_forecast(header, detail):
    daily = (
        header.groupby("tanggal_order")
        .agg(
            omzet=("total_bayar_transaksi", "sum"),
            jumlah_transaksi=("id_transaksi", "nunique")
        )
        .reset_index()
        .rename(columns={"tanggal_order": "tanggal"})
        .sort_values("tanggal")
        .reset_index(drop=True)
    )

    # Lengkapi tanggal yang tidak memiliki transaksi agar urutan lag harian benar.
    all_dates = pd.date_range(daily["tanggal"].min(), daily["tanggal"].max(), freq="D")
    daily = (
        daily.set_index("tanggal")
        .reindex(all_dates, fill_value=0)
        .rename_axis("tanggal")
        .reset_index()
    )
    daily["hari_minggu"] = daily["tanggal"].dt.dayofweek
    daily["adalah_weekend"] = (daily["hari_minggu"] >= 5).astype(int)
    daily["hari_ke"] = (daily["tanggal"] - daily["tanggal"].min()).dt.days
    daily["omzet_lag1"] = daily["omzet"].shift(1)
    daily["omzet_lag3"] = daily["omzet"].shift(3)
    daily["omzet_lag7"] = daily["omzet"].shift(7)
    daily["omzet_ma7"] = daily["omzet"].shift(1).rolling(7, min_periods=1).mean()

    feature_cols = [
        "hari_ke", "hari_minggu", "adalah_weekend",
        "omzet_lag1", "omzet_lag3", "omzet_lag7"
    ]
    model_data = daily.dropna(subset=feature_cols).reset_index(drop=True)
    if len(model_data) < 20:
        return daily, None, None, None, None, None

    split_idx = int(len(model_data) * 0.8)
    train = model_data.iloc[:split_idx]
    test = model_data.iloc[split_idx:]
    X_train, y_train = train[feature_cols], train["omzet"]
    X_test, y_test = test[feature_cols], test["omzet"]

    def metrics(y_true, y_pred, name):
        denom = np.where(np.asarray(y_true) == 0, np.nan, np.asarray(y_true))
        mape = np.nanmean(np.abs((np.asarray(y_true) - np.asarray(y_pred)) / denom)) * 100
        return {
            "Model": name,
            "MAE (Rp)": mean_absolute_error(y_true, y_pred),
            "RMSE (Rp)": np.sqrt(mean_squared_error(y_true, y_pred)),
            "MAPE (%)": mape,
            "R²": r2_score(y_true, y_pred)
        }

    baseline_pred = test["omzet_ma7"]
    results = [metrics(y_test, baseline_pred, "Baseline (MA-7)")]
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=8, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42
        )
    }
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
        results.append(metrics(y_test, model.predict(X_test), name))

    result_df = pd.DataFrame(results)
    ml_results = result_df[result_df["Model"] != "Baseline (MA-7)"]
    best_name = ml_results.sort_values("MAE (Rp)").iloc[0]["Model"]

    # Latih ulang model terbaik menggunakan seluruh data yang tersedia.
    best_model = models[best_name]
    best_model.fit(model_data[feature_cols], model_data["omzet"])

    # Prediksi rekursif 7 hari ke depan seperti alur notebook.
    last_date = daily["tanggal"].max()
    values = daily["omzet"].tolist()
    last_day_number = int(daily["hari_ke"].iloc[-1])
    forecasts = []
    for step in range(1, 8):
        future_date = last_date + pd.Timedelta(days=step)
        x_future = pd.DataFrame([{
            "hari_ke": last_day_number + step,
            "hari_minggu": future_date.dayofweek,
            "adalah_weekend": int(future_date.dayofweek >= 5),
            "omzet_lag1": values[-1],
            "omzet_lag3": values[-3],
            "omzet_lag7": values[-7]
        }])[feature_cols]
        prediction = max(0, float(best_model.predict(x_future)[0]))
        forecasts.append({
            "tanggal": future_date,
            "hari": [
                "Senin", "Selasa", "Rabu", "Kamis",
                "Jumat", "Sabtu", "Minggu"
            ][future_date.dayofweek],
            "prediksi_omzet": prediction
        })
        values.append(prediction)

    forecast_df = pd.DataFrame(forecasts)
    aov = header["total_bayar_transaksi"].mean()
    avg_items = detail["quantity_produk"].sum() / header["id_transaksi"].nunique()
    forecast_df["estimasi_transaksi"] = (
        forecast_df["prediksi_omzet"] / aov
    ).round().astype(int)
    forecast_df["estimasi_total_porsi"] = (
        forecast_df["estimasi_transaksi"] * avg_items
    ).round().astype(int)

    # Prediksi model terpilih pada bagian test untuk grafik evaluasi.
    best_test_model = trained[best_name]
    test_plot = test[["tanggal", "omzet"]].copy()
    test_plot["prediksi"] = best_test_model.predict(X_test)
    test_plot["baseline"] = baseline_pred.values

    return daily, result_df, forecast_df, best_name, test_plot, {
        "aov": aov, "avg_items": avg_items, "feature_cols": feature_cols
    }

# -------------------- SIDEBAR / DATA --------------------
st.sidebar.header("📁 Data transaksi")
st.sidebar.write(
    "Unggah dua CSV hasil dataset Bacitul. Gunakan file final yang sudah "
    "menggabungkan data awal dan data retraining v2."
)
header_file = st.sidebar.file_uploader(
    "Tabel transaksi header (CSV)", type=["csv"], key="header"
)
detail_file = st.sidebar.file_uploader(
    "Tabel transaksi detail (CSV)", type=["csv"], key="detail"
)

header_cols = [
    "id_transaksi", "tanggal_order", "jam_order",
    "metode_pembayaran", "channel_penjualan", "total_bayar_transaksi"
]
detail_cols = [
    "id_transaksi", "kategori", "nama_produk", "quantity_produk",
    "harga_satuan_produk", "nama_topping", "quantity_topping",
    "harga_satuan_topping", "total_harga_item"
]

if header_file is None or detail_file is None:
    st.info("Silakan unggah kedua file CSV pada sidebar untuk membuka dashboard.")
    st.markdown("""
    **File yang dibutuhkan:**
    - `tbl_transaksi_header.csv`
    - `tbl_transaksi_detail.csv`

    Jika memakai data retraining v2, gabungkan data lama dan data v2 terlebih dahulu
    seperti proses pada notebook, lalu unggah hasil gabungannya.
    """)
    st.stop()

header_raw = load_csv(header_file, header_cols, "tabel header")
detail_raw = load_csv(detail_file, detail_cols, "tabel detail")
if header_raw is None or detail_raw is None:
    st.stop()

header, detail, merged = prepare_data(header_raw, detail_raw)
if header.empty or detail.empty or merged.empty:
    st.error("Data kosong setelah proses pembersihan atau kedua tabel tidak memiliki relasi.")
    st.stop()

# -------------------- NAVIGATION --------------------
page = st.sidebar.radio(
    "Navigasi",
    ["Ringkasan", "Analisis Penjualan", "Prediksi Omzet", "Data & Kualitas"]
)

total_omzet = header["total_bayar_transaksi"].sum()
total_transaksi = header["id_transaksi"].nunique()
aov_value = header["total_bayar_transaksi"].mean()
start_date = header["tanggal_order"].min().date()
end_date = header["tanggal_order"].max().date()

if page == "Ringkasan":
    st.subheader("Ringkasan Performa Bacitul")
    st.caption(f"Periode data: {start_date} sampai {end_date}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Omzet", rupiah(total_omzet))
    c2.metric("Jumlah Transaksi", f"{total_transaksi:,}".replace(",", "."))
    c3.metric("Rata-rata Transaksi (AOV)", rupiah(aov_value))
    c4.metric("Jumlah Item Detail", f"{len(detail):,}".replace(",", "."))

    daily_sales = header.groupby("tanggal_order", as_index=False)["total_bayar_transaksi"].sum()
    daily_sales = daily_sales.rename(columns={
        "tanggal_order": "Tanggal", "total_bayar_transaksi": "Omzet"
    })
    fig = px.line(
        daily_sales, x="Tanggal", y="Omzet", markers=True,
        title="Tren Omzet Harian"
    )
    fig.update_layout(yaxis_tickprefix="Rp ", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    channel = header.groupby("channel_penjualan", as_index=False).agg(
        omzet=("total_bayar_transaksi", "sum"),
        transaksi=("id_transaksi", "nunique")
    ).sort_values("omzet", ascending=False)
    with left:
        st.plotly_chart(
            px.pie(channel, names="channel_penjualan", values="omzet",
                   hole=0.45, title="Kontribusi Omzet per Channel"),
            use_container_width=True
        )
    with right:
        payment = header.groupby("metode_pembayaran", as_index=False).size()
        payment = payment.rename(columns={"size": "jumlah_transaksi"})
        st.plotly_chart(
            px.bar(payment, x="metode_pembayaran", y="jumlah_transaksi",
                   title="Transaksi Berdasarkan Metode Pembayaran"),
            use_container_width=True
        )

elif page == "Analisis Penjualan":
    st.subheader("Analisis Eksploratif Penjualan")
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Menu & Topping", "Channel", "Pembayaran", "Peak Hours", "AOV"
    ])

    with tab1:
        menu = merged.groupby(["kategori", "nama_produk"], as_index=False).agg(
            total_qty=("quantity_produk", "sum"),
            total_pendapatan=("total_harga_item", "sum")
        ).sort_values("total_qty", ascending=False)
        category = st.selectbox("Pilih kategori menu", sorted(menu["kategori"].dropna().unique()))
        menu_cat = menu[menu["kategori"] == category].sort_values("total_qty", ascending=False)
        st.plotly_chart(
            px.bar(menu_cat, x="nama_produk", y="total_qty",
                   title=f"Jumlah Produk Terjual - {category}",
                   labels={"nama_produk": "Nama Produk", "total_qty": "Jumlah Terjual"}),
            use_container_width=True
        )
        st.dataframe(menu_cat, use_container_width=True, hide_index=True)

        toppings = merged[merged["nama_topping"].notna() & (merged["nama_topping"] != "Tidak Ada")]
        toppings = toppings.groupby("nama_topping", as_index=False)["quantity_topping"].sum()
        toppings = toppings.sort_values("quantity_topping", ascending=False)
        st.plotly_chart(
            px.bar(toppings, x="nama_topping", y="quantity_topping",
                   title="Topping Terpopuler"),
            use_container_width=True
        )

    with tab2:
        channel = header.groupby("channel_penjualan", as_index=False).agg(
            jumlah_transaksi=("id_transaksi", "nunique"),
            total_pendapatan=("total_bayar_transaksi", "sum")
        )
        channel["kontribusi_%"] = channel["total_pendapatan"] / channel["total_pendapatan"].sum() * 100
        st.plotly_chart(
            px.bar(channel, x="channel_penjualan", y="total_pendapatan",
                   title="Omzet per Channel", text_auto=".2s"),
            use_container_width=True
        )
        st.dataframe(channel, use_container_width=True, hide_index=True)

    with tab3:
        payment = header.groupby("metode_pembayaran", as_index=False).agg(
            jumlah_penggunaan=("id_transaksi", "nunique"),
            total_nominal=("total_bayar_transaksi", "sum")
        )
        payment["persentase"] = payment["jumlah_penggunaan"] / payment["jumlah_penggunaan"].sum() * 100
        st.plotly_chart(
            px.pie(payment, names="metode_pembayaran", values="jumlah_penggunaan",
                   title="Proporsi Metode Pembayaran", hole=0.4),
            use_container_width=True
        )
        st.dataframe(payment, use_container_width=True, hide_index=True)

    with tab4:
        peak = header.groupby("jam", as_index=False).agg(
            jumlah_transaksi=("id_transaksi", "nunique")
        ).sort_values("jam")
        st.plotly_chart(
            px.bar(peak, x="jam", y="jumlah_transaksi",
                   title="Volume Transaksi Berdasarkan Jam",
                   labels={"jam": "Jam Pemesanan", "jumlah_transaksi": "Jumlah Transaksi"}),
            use_container_width=True
        )
        st.write("Tiga jam dengan transaksi terbanyak:")
        st.dataframe(
            peak.nlargest(3, "jumlah_transaksi"),
            use_container_width=True, hide_index=True
        )

    with tab5:
        aov = header.groupby("channel_penjualan", as_index=False).agg(
            total_transaksi=("id_transaksi", "nunique"),
            total_sales=("total_bayar_transaksi", "sum")
        )
        aov["AOV"] = aov["total_sales"] / aov["total_transaksi"]
        st.metric("AOV Keseluruhan", rupiah(header["total_bayar_transaksi"].mean()))
        st.plotly_chart(
            px.bar(aov, x="channel_penjualan", y="AOV",
                   title="Average Order Value per Channel"),
            use_container_width=True
        )
        st.dataframe(aov, use_container_width=True, hide_index=True)

elif page == "Prediksi Omzet":
    st.subheader("Pemodelan dan Prediksi Omzet Harian")
    st.write(
        "Model menggunakan fitur kalender dan lag omzet H-1, H-3, dan H-7. "
        "Data dibagi secara temporal: 80% awal untuk training dan 20% akhir untuk testing."
    )
    with st.spinner("Melatih model dan menghitung proyeksi 7 hari..."):
        daily, results, forecast, best_name, test_plot, info = build_forecast(header, detail)

    if results is None:
        st.warning(
            "Data belum cukup untuk pemodelan. Dibutuhkan setidaknya sekitar 30 hari "
            "data harian agar fitur lag dan evaluasi model dapat dibentuk."
        )
        st.stop()

    best_row = results[results["Model"] == best_name].iloc[0]
    baseline_row = results[results["Model"] == "Baseline (MA-7)"].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Model Terbaik", best_name)
    b.metric("MAPE", f"{best_row['MAPE (%)']:.2f}%")
    c.metric("MAE", rupiah(best_row["MAE (Rp)"]))

    st.markdown("#### Perbandingan Model")
    display_results = results.copy()
    for col in ["MAE (Rp)", "RMSE (Rp)"]:
        display_results[col] = display_results[col].map(rupiah)
    display_results["MAPE (%)"] = display_results["MAPE (%)"].map(
        lambda x: f"{x:.2f}%" if pd.notna(x) else "-"
    )
    st.dataframe(display_results, use_container_width=True, hide_index=True)

    if best_row["MAE (Rp)"] < baseline_row["MAE (Rp)"]:
        st.success("Model terbaik memiliki MAE lebih rendah daripada baseline MA-7.")
    else:
        st.warning("Model ML belum mengalahkan baseline MA-7 berdasarkan MAE.")

    st.plotly_chart(
        px.line(test_plot, x="tanggal", y=["omzet", "prediksi", "baseline"],
                markers=True, title="Perbandingan Omzet Aktual, Prediksi, dan Baseline",
                labels={"value": "Omzet (Rp)", "tanggal": "Tanggal", "variable": "Seri"}),
        use_container_width=True
    )

    st.markdown("#### Proyeksi Omzet 7 Hari ke Depan")
    st.metric("Total Prediksi 7 Hari", rupiah(forecast["prediksi_omzet"].sum()))
    st.dataframe(
        forecast.assign(
            prediksi_omzet=forecast["prediksi_omzet"].map(rupiah)
        ),
        use_container_width=True, hide_index=True
    )
    hist = daily.tail(30)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist["tanggal"], y=hist["omzet"], mode="lines+markers",
        name="Omzet Historis"
    ))
    fig.add_trace(go.Scatter(
        x=forecast["tanggal"], y=forecast["prediksi_omzet"],
        mode="lines+markers", name="Prediksi 7 Hari", line=dict(dash="dash")
    ))
    fig.update_layout(title="Historis 30 Hari Terakhir dan Proyeksi",
                      xaxis_title="Tanggal", yaxis_title="Omzet (Rp)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Estimasi Transaksi dan Kebutuhan Porsi")
    st.caption(
        f"AOV historis: {rupiah(info['aov'])} | "
        f"Rata-rata item per transaksi: {info['avg_items']:.2f}"
    )
    st.dataframe(
        forecast[["tanggal", "hari", "estimasi_transaksi", "estimasi_total_porsi"]],
        use_container_width=True, hide_index=True
    )

    csv = forecast.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Unduh hasil prediksi (CSV)",
        data=csv,
        file_name="prediksi_omzet_bacitul_7_hari.csv",
        mime="text/csv"
    )

elif page == "Data & Kualitas":
    st.subheader("Pemeriksaan Data dan Hasil Integrasi")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris Header", f"{len(header):,}")
    c2.metric("Baris Detail", f"{len(detail):,}")
    c3.metric("Baris Hasil INNER JOIN", f"{len(merged):,}")

    orphan = len(set(detail["id_transaksi"]) - set(header["id_transaksi"]))
    st.write(f"Jumlah detail tanpa pasangan header: **{orphan:,}**")
    st.write("Pemeriksaan missing value:")
    missing_header = header_raw.isna().sum().rename("Missing Header")
    missing_detail = detail_raw.isna().sum().rename("Missing Detail")
    missing = pd.concat([missing_header, missing_detail], axis=1).fillna(0).astype(int)
    st.dataframe(missing, use_container_width=True)

    st.markdown("#### Rekonsiliasi Keuangan")
    detail_sum = merged.groupby("id_transaksi")["total_harga_item"].sum()
    header_sum = header.set_index("id_transaksi")["total_bayar_transaksi"]
    reconciliation = pd.concat(
        [header_sum.rename("total_header"), detail_sum.rename("total_detail")],
        axis=1
    ).dropna()
    reconciliation["selisih"] = (
        reconciliation["total_header"] - reconciliation["total_detail"]
    )
    matched = int((reconciliation["selisih"] == 0).sum())
    st.metric(
        "Transaksi dengan total header = total detail",
        f"{matched:,} / {len(reconciliation):,}"
    )
    st.dataframe(reconciliation.head(20), use_container_width=True)

    with st.expander("Lihat preview tabel header"):
        st.dataframe(header.head(20), use_container_width=True)
    with st.expander("Lihat preview tabel detail"):
        st.dataframe(detail.head(20), use_container_width=True)

st.sidebar.divider()
st.sidebar.caption("Bacitul Analytics • CRISP-DM • Streamlit")
