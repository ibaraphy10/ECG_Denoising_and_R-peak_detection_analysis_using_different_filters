import streamlit as st
import wfdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from scipy.signal import (
    find_peaks,
    butter,
    sosfiltfilt,
    firwin,
    filtfilt,
    welch,
    iirnotch,
    freqz,
    sosfreqz
)




# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------


st.set_page_config(
    page_title="ECG Denoising and R-Peak Detection analysis",
    layout="wide"
)


st.title("ECG Denoising and R-Peak Detection analysis")


st.write(
    "EE4999 Signal Processing Project | IIT Madras BS Degree Programme"
   
)
st.write("**Student Name:** Iba Raphy")
st.write("**Roll Number:** 23F3000506")
st.write("**Project Code:** P-1792663712016 (Custom Project)")


st.divider()




# Project overview
st.header("Project Overview")




st.write(
    "This project investigates how different digital filtering techniques affect R-peak detection in ECG signals."


"""The filtering approaches compared are:


- Original ECG (Baseline)
- Butterworth Bandpass Filter
- FIR Windowed Filter
- Notch + Butterworth Bandpass Filter"""
)






# --------------------------------------------------
# 2. EVALUATION FUNCTION
# --------------------------------------------------


def evaluate_peaks(
    reference_samples,
    detected_samples,
    fs,
    tolerance_sec=0.15
):


    reference = np.sort(
        np.asarray(reference_samples, dtype=int)
    )


    detected = np.sort(
        np.asarray(detected_samples, dtype=int)
    )


    tolerance = int(round(tolerance_sec * fs))


    i = 0
    j = 0
    matches = []


    while i < len(reference) and j < len(detected):


        difference = detected[j] - reference[i]


        if abs(difference) <= tolerance:
            matches.append(
                (reference[i], detected[j])
            )
            i += 1
            j += 1


        elif difference < -tolerance:
            j += 1


        else:
            i += 1


    TP = len(matches)
    FP = len(detected) - TP
    FN = len(reference) - TP


    precision = (
        TP / (TP + FP)
        if (TP + FP) > 0 else 0
    )


    sensitivity = (
        TP / (TP + FN)
        if (TP + FN) > 0 else 0
    )


    f1_score = (
        2 * precision * sensitivity /
        (precision + sensitivity)
        if (precision + sensitivity) > 0 else 0
    )


    timing_errors_ms = [
        abs(detected_sample - reference_sample)
        / fs * 1000
        for reference_sample, detected_sample in matches
    ]


    mean_error_ms = (
        np.mean(timing_errors_ms)
        if timing_errors_ms else np.nan
    )


    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "Precision": precision,
        "Sensitivity": sensitivity,
        "F1-score": f1_score,
        "Mean timing error (ms)": mean_error_ms
    }




# --------------------------------------------------
# 3. LOAD DATA AND RUN COMPLETE EXPERIMENT
# --------------------------------------------------


@st.cache_data(show_spinner=False)
def run_analysis():


    # Load MIT-BIH Record 100


    record = wfdb.rdrecord(
        "100",
        pn_dir="mitdb"
    )


    ecg = record.p_signal
    fs = record.fs


    signal = ecg[:, 0]


    # Load expert annotations


    annotations = wfdb.rdann(
        "100",
        "atr",
        pn_dir="mitdb"
    )


    beat_symbols = {
        "N", "L", "R", "B", "A", "a", "J", "S", "V",
        "r", "F", "e", "j", "n", "E", "/", "f", "Q", "?"
    }


    beat_samples = np.array([
        sample
        for sample, symbol in zip(
            annotations.sample,
            annotations.symbol
        )
        if symbol in beat_symbols
    ])


    # ----------------------------------------------
    # ORIGINAL ECG - BASELINE
    # ----------------------------------------------


    detected_peaks, _ = find_peaks(
        signal,
        distance=int(0.25 * fs),
        prominence=0.5
    )


    baseline_results = evaluate_peaks(
        beat_samples,
        detected_peaks,
        fs
    )


    # ----------------------------------------------
    # BUTTERWORTH BANDPASS FILTER
    # ----------------------------------------------


    lowcut = 0.5
    highcut = 40.0
    filter_order = 4


    sos = butter(
        filter_order,
        [lowcut, highcut],
        btype="bandpass",
        fs=fs,
        output="sos"
    )


    ecg_butterworth = sosfiltfilt(
        sos,
        signal
    )


    butterworth_peaks, _ = find_peaks(
        ecg_butterworth,
        distance=int(0.25 * fs),
        prominence=0.5
    )


    butterworth_results = evaluate_peaks(
        beat_samples,
        butterworth_peaks,
        fs
    )


    # ----------------------------------------------
    # FIR WINDOWED FILTER
    # ----------------------------------------------


    numtaps = 1001


    fir_coefficients = firwin(
        numtaps,
        [0.5, 40.0],
        pass_zero=False,
        window="hamming",
        fs=fs
    )


    ecg_fir = filtfilt(
        fir_coefficients,
        [1.0],
        signal
    )


    fir_peaks, _ = find_peaks(
        ecg_fir,
        distance=int(0.25 * fs),
        prominence=0.5
    )


    fir_results = evaluate_peaks(
        beat_samples,
        fir_peaks,
        fs
    )


    # ----------------------------------------------
    # WELCH PSD ANALYSIS
    # ----------------------------------------------


    frequencies, psd = welch(
        signal,
        fs=fs,
        nperseg=65536
    )


    mask_50 = (
        (frequencies >= 49) &
        (frequencies <= 51)
    )


    mask_60 = (
        (frequencies >= 59) &
        (frequencies <= 61)
    )


    peak_50 = frequencies[mask_50][
        np.argmax(psd[mask_50])
    ]


    peak_60 = frequencies[mask_60][
        np.argmax(psd[mask_60])
    ]


    # ----------------------------------------------
    # NOTCH + BUTTERWORTH BANDPASS
    # ----------------------------------------------


    notch_frequency = 60
    quality_factor = 30


    b_notch, a_notch = iirnotch(
        notch_frequency,
        quality_factor,
        fs=fs
    )


    ecg_notched = filtfilt(
        b_notch,
        a_notch,
        signal
    )


    sos_bandpass = butter(
        4,
        [0.5, 40.0],
        btype="bandpass",
        fs=fs,
        output="sos"
    )


    ecg_notch_bandpass = sosfiltfilt(
        sos_bandpass,
        ecg_notched
    )


    notch_bandpass_peaks, _ = find_peaks(
        ecg_notch_bandpass,
        distance=int(0.25 * fs),
        prominence=0.5
    )


    notch_bandpass_results = evaluate_peaks(
        beat_samples,
        notch_bandpass_peaks,
        fs
    )


    # ----------------------------------------------
    # MASTER COMPARISON
    # ----------------------------------------------


    results = {
        "Original ECG": baseline_results,
        "Butterworth": butterworth_results,
        "FIR": fir_results,
        "Notch + Bandpass": notch_bandpass_results
    }


    comparison_df = pd.DataFrame.from_dict(
        results,
        orient="index"
    )


    # ----------------------------------------------
    # NOTCH CONTRIBUTION CHECK
    # ----------------------------------------------


    difference = (
        ecg_notch_bandpass - ecg_butterworth
    )


    rms_difference = np.sqrt(
        np.mean(difference ** 2)
    )


    rms_butterworth = np.sqrt(
        np.mean(ecg_butterworth ** 2)
    )


    relative_difference = (
        100 * rms_difference / rms_butterworth
        if rms_butterworth > 0 else np.nan
    )


    return {
        "ecg": ecg,
        "signal": signal,
        "fs": fs,
        "beat_samples": beat_samples,
        "signals": {
            "Original ECG": signal,
            "Butterworth": ecg_butterworth,
            "FIR": ecg_fir,
            "Notch + Bandpass": ecg_notch_bandpass
        },
        "detections": {
            "Original ECG": detected_peaks,
            "Butterworth": butterworth_peaks,
            "FIR": fir_peaks,
            "Notch + Bandpass": notch_bandpass_peaks
        },
        "results": results,
        "comparison_df": comparison_df,
        "peak_50": peak_50,
        "peak_60": peak_60,
        "psd": psd,
        "frequencies": frequencies,
        "sos": sos,
        "fir_coefficients": fir_coefficients,
        "sos_bandpass": sos_bandpass,
        "b_notch": b_notch,
        "a_notch": a_notch,
        "rms_difference": rms_difference,
        "relative_difference": relative_difference
    }




# --------------------------------------------------
# 4. RUN ANALYSIS
# --------------------------------------------------


st.markdown("---")
st.header("ECG Denoising and R-Peak Detection analysis")


with st.spinner(
    "Loading MIT-BIH data and running the filtering experiments..."
):


    data = run_analysis()






# --------------------------------------------------
# 5. DATASET INFORMATION
# --------------------------------------------------


st.subheader("Dataset Information")


col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "Sampling Frequency",
    f"{data['fs']} Hz"
)


col2.metric(
    "Duration",
    f"{len(data['signal']) / data['fs'] / 60:.2f} min"
)


col3.metric(
    "ECG Samples",
    f"{len(data['signal']):,}"
)


col4.metric(
    "Expert Heartbeats",
    f"{len(data['beat_samples']):,}"
)


st.write(
    "Dataset: MIT-BIH Arrhythmia Database | "
    "Record 100 | MLII Channel"
)




# --------------------------------------------------
# 6. FILTER SELECTION AND INDIVIDUAL RESULTS
# --------------------------------------------------


st.divider()
st.subheader("Individual Filtering Results")


selected_method = st.selectbox(
    "Select a filtering approach",
    [
        "Original ECG",
        "Butterworth",
        "FIR",
        "Notch + Bandpass"
    ]
)


selected_result = data["results"][selected_method]


st.markdown(f"### {selected_method}")


col1, col2, col3 = st.columns(3)


col1.metric("True Positives", selected_result["TP"])
col2.metric("False Positives", selected_result["FP"])
col3.metric("False Negatives", selected_result["FN"])


col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "Precision",
    f"{selected_result['Precision']:.4f}"
)


col2.metric(
    "Sensitivity",
    f"{selected_result['Sensitivity']:.4f}"
)


col3.metric(
    "F1-score",
    f"{selected_result['F1-score']:.4f}"
)


col4.metric(
    "Mean Timing Error",
    f"{selected_result['Mean timing error (ms)']:.4f} ms"
)




# --------------------------------------------------
# 7. ECG WAVEFORM AND R-PEAK VISUALISATION
# --------------------------------------------------


st.markdown("---")
st.subheader("ECG Waveform and R-Peak Detection")


st.write(
    "The following plot displays the first 10 seconds "
    "of the selected ECG signal."
)


signal = data["signals"][selected_method]
detections = data["detections"][selected_method]
reference = data["beat_samples"]
fs = data["fs"]


start = 0
end = min(10 * fs, len(signal))


detected_in_range = detections[
    (detections >= start) &
    (detections < end)
]


reference_in_range = reference[
    (reference >= start) &
    (reference < end)
]


x = np.arange(start, end) / fs


fig, ax = plt.subplots(figsize=(14, 5))


ax.plot(
    x,
    signal[start:end],
    linewidth=0.8,
    label="ECG Signal"
)


ax.scatter(
    reference_in_range / fs,
    signal[reference_in_range],
    color="red",
    marker="o",
    s=35,
    label="Expert Annotations"
)


ax.scatter(
    detected_in_range / fs,
    signal[detected_in_range],
    color="green",
    marker="x",
    s=40,
    label="Computer Detections"
)


ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude (mV)")
ax.set_title(f"{selected_method}: R-Peak Detection")
ax.legend()
ax.grid(alpha=0.3)


st.pyplot(fig)
plt.close(fig)




# --------------------------------------------------
# 8. MASTER PERFORMANCE COMPARISON
# --------------------------------------------------


st.markdown("---")
st.subheader("Comparative Performance Analysis")


st.write(
    "Performance of the four approaches against "
    "the expert annotations."
)


st.dataframe(
    data["comparison_df"].round(4),
    use_container_width=True
)




# --------------------------------------------------
# 9. TIMING ERROR COMPARISON
# --------------------------------------------------


st.subheader("Mean R-Peak Timing Error")


comparison_df = data["comparison_df"]


fig, ax = plt.subplots(figsize=(10, 5))


ax.bar(
    comparison_df.index,
    comparison_df["Mean timing error (ms)"]
)


ax.set_ylabel("Mean timing error (ms)")
ax.set_title(
    "Mean R-Peak Timing Error Across Filtering Methods"
)


ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.3)


st.pyplot(fig)
plt.close(fig)




# --------------------------------------------------
# 10. FILTER FREQUENCY RESPONSES
# --------------------------------------------------


st.markdown("---")
st.subheader("Filter Frequency Response")


fs = data["fs"]


freq_bw, h_bw = sosfreqz(
    data["sos"],
    worN=8192,
    fs=fs
)


freq_fir, h_fir = freqz(
    data["fir_coefficients"],
    worN=8192,
    fs=fs
)


freq_bp, h_bp = sosfreqz(
    data["sos_bandpass"],
    worN=8192,
    fs=fs
)


freq_notch, h_notch = freqz(
    data["b_notch"],
    data["a_notch"],
    worN=8192,
    fs=fs
)


h_combined = h_notch * h_bp


fig, ax = plt.subplots(figsize=(12, 5))


ax.plot(
    freq_bw,
    20 * np.log10(np.maximum(abs(h_bw), 1e-12)),
    label="Butterworth"
)


ax.plot(
    freq_fir,
    20 * np.log10(np.maximum(abs(h_fir), 1e-12)),
    label="FIR"
)


ax.plot(
    freq_bp,
    20 * np.log10(np.maximum(abs(h_combined), 1e-12)),
    label="Notch + Bandpass"
)


ax.set_xlim(0, 100)
ax.set_ylim(-100, 5)


ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Magnitude (dB)")
ax.set_title("Frequency Response of Filtering Approaches")
ax.legend()
ax.grid(alpha=0.3)


st.pyplot(fig)
plt.close(fig)




# --------------------------------------------------
# 11. NOTCH FILTER ANALYSIS
# --------------------------------------------------


st.markdown("---")
st.subheader("Power-Line Interference and Notch Analysis")


col1, col2 = st.columns(2)


col1.metric(
    "Peak near 50 Hz",
    f"{data['peak_50']:.4f} Hz"
)


col2.metric(
    "Peak near 60 Hz",
    f"{data['peak_60']:.4f} Hz"
)


st.write(
    "The 60 Hz notch was selected based on the "
    "Welch power spectral density analysis."
)


st.metric(
    "Relative Difference: Notch + Bandpass vs Butterworth",
    f"{data['relative_difference']:.4f}%"
)


st.write(
    "The small difference indicates that the additional "
    "notch stage had limited effect because the "
    "0.5–40 Hz bandpass already attenuates frequencies "
    "above 40 Hz."
)


# --------------------------------------------------
# 12. INTERPRETATION
# --------------------------------------------------


st.markdown("---")
st.header("Results and Interpretation")


st.markdown("""
- All four approaches achieved the same TP, FP and FN counts
  in this Record 100 experiment.
- The F1-score was approximately 0.9996 for every approach.
""")


st.markdown(
    """
    <ul>
        <li style="color: #F4B942; font-weight: 700;">
            Main finding of the project is that the filtered
            signals showed lower mean R-peak timing error
            than the original ECG.
        </li>
    </ul>
    """,
    unsafe_allow_html=True
)


st.markdown("""
- Butterworth and Notch + Bandpass produced the lowest
  mean timing error in this experiment.
- The additional notch stage had only a small effect.
""")


st.write(
    "These findings are based on MIT-BIH Record 100 only. "
    "Kindly note these results should not be generalised to every ECG recording "
    "without testing additional records and noise conditions."
)







