import streamlit as st

st.set_page_config(page_title="Sentiment Analysis App")

st.title("🎬 Sentiment Analysis App")
st.write("Choose a model and analyze sentiment")

# 🔹 Model Selection
model_choice = st.selectbox(
    "Select Model",
    [
        "Naive Bayes",
        "Logistic Regression",
        "SVM",
        "LSTM",
        "BERT"
    ]
)

# 🔹 Accuracy Display
model_accuracy = {
    "Naive Bayes": "0.8606",
    "Logistic Regression": "0.8854",
    "SVM": "0.8734",
    "LSTM": "0.8165",
    "BERT": "0.8840"
}

st.info(f"Model Accuracy: {model_accuracy[model_choice]}")

# 🔹 Input
user_input = st.text_area("Enter your text:")

# 🔹 Load model ONCE (important optimization)
@st.cache_resource
def load_predict():
    from predict import predict
    return predict

predict_func = load_predict()

# 🔹 Button
if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter text")
    else:
        try:
            result = predict_func(user_input, model_choice)

            st.subheader("Result")

            st.write("**Sentiment:**", result["sentiment"])
            st.write("**Subjectivity:**", result["subjectivity"])

            # UI styling
            if result["sentiment"] == "Positive":
                st.success("😊 Positive")
            else:
                st.error("😠 Negative")

        except Exception as e:
            st.error(f"Error: {e}")