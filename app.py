import streamlit as st

# Page config
st.set_page_config(page_title="Faculty Email Assistant", page_icon="📧")

st.title("📧 Faculty Email Draft Assistant")

# User input
user_input = st.text_area("Enter your request:")
name = st.text_input("Your Name", "Student")
tone = st.selectbox("Select Tone", ["Formal", "Polite", "Friendly"])

# Email generator function (NO API)
def generate_email(request, tone):
    if tone == "Formal":
        return f"""
Dear Sir/Madam,

I would like to request permission regarding the following:

{request}.

I kindly request you to consider my situation and grant approval.

Thank you for your time and understanding.

Yours sincerely,  
{name}
"""

    elif tone == "Polite":
        return f"""
Respected Sir/Madam,

I hope you are doing well.

I would like to request {request}. I would be very grateful if you could kindly grant me permission.

Thank you for your consideration.

Regards,  
{name}
"""

    else:  # Friendly
        return f"""
Hello Sir/Madam,

I wanted to let you know that {request}. Please let me know if that works.

Thanks a lot!

Best,  
{name}
"""

# Button
if st.button("Generate Email"):
    if user_input.strip() == "":
        st.warning("Please enter your request.")
    else:
        email = generate_email(user_input, tone)
        st.text_area("Generated Email:", email, height=250)