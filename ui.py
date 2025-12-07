import streamlit as st
from inference.infer import infer


# --- Streamlit UI Components ---
# if not test_sentence.strip():
#         return "الرجاء إدخال جملة للتشكيل." # Please enter a sentence for diacritization.
    
st.title("Arabic Text Diacritization Tool ✍️")
st.markdown("استخدم الأداة لتشكيل الجملة العربية التي تدخلها بناءً على نموذج التعلم الآلي المختار.")
st.markdown("---")

# 1. Model Selector
st.header("اختيار نموذج التعلم الآلي")
model_options = {
    "BiLSTM": "bilstm",
    "BiGRU": "bigru",
    "BiRNN": "birnn",
    "BiLSTM-onehot": "bilstm-onehot",
    "CRF (Conditional Random Field)": "crf" 
    # Added CRF as it's a common baseline/alternative in this task
}

# The user sees the keys (e.g., "BiLSTM"), but the selected_display_name
# will be the key's value.
selected_display_name = st.selectbox(
    "الرجاء اختيار النموذج:",
    options=list(model_options.keys()),
    index=0 # BiLSTM is pre-selected
)

# Map the selected display name back to the model_type string for the infer function
selected_model_type = model_options[selected_display_name]


# 2. Arabic Text Input
st.header("إدخال الجملة العربية")

# Using st.text_area for multi-line input, which is often better for sentences/paragraphs
arabic_sentence = st.text_area(
    "أدخل الجملة العربية غير المشكّلة هنا:",
    placeholder="مثال: هذا هو النص العربي بدون تشكيل",
    height=200
)


# 3. Process Button and Output
st.header("النتيجة")

if st.button("تشكيل الجملة"):
    if not arabic_sentence.strip():
        st.warning("الرجاء إدخال جملة عربية للبدء في التشكيل.")
    else:
        # Show a spinner while processing
        with st.spinner(f"جاري تشكيل الجملة باستخدام نموذج {selected_display_name}..."):
            # Call the infer function
            diacritized_result = infer(
                model_type=selected_model_type, 
                test_sentence=arabic_sentence
            )
            
            # Display the result
            st.success("تم التشكيل بنجاح!")
            # Use markdown with RTL (Right-to-Left) styling for better Arabic display
            # You might need to use st.markdown with CSS/HTML for robust RTL if st.write/st.text_area is not sufficient
            st.markdown(f"**النموذج المستخدم:** `{selected_model_type}`")
            
            # Display the final diacritized sentence clearly
            st.text_area(
                "الجملة المشكّلة:",
                value=diacritized_result,
                height=200,
            )

st.markdown("---")
st.caption("تأكد من أن بيئة Python الخاصة بك تدعم التعامل مع النص العربي بشكل صحيح.")