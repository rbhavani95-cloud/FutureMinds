# Personal Finance Chatbot with Granite 3.2-2B and Gojo Character
# Run this in Google Colab

# Install required packages
!pip install -q transformers torch gradio accelerate bitsandbytes

import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import re
import json
from datetime import datetime
import base64
from io import BytesIO
import requests

# Configuration for model loading
class FinanceChatbotConfig:
    MODEL_NAME = "ibm-granite/granite-3.2-2b-instruct"
    MAX_LENGTH = 1024
    TEMPERATURE = 0.7
    TOP_P = 0.9
    
# Load model with 4-bit quantization for Colab compatibility
def load_model():
    print("Loading Granite 3.2-2B model...")
    
    # Quantization config for memory efficiency
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        FinanceChatbotConfig.MODEL_NAME,
        trust_remote_code=True
    )
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        FinanceChatbotConfig.MODEL_NAME,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    return tokenizer, model

# Initialize model
tokenizer, model = load_model()

# Financial knowledge base and prompts
FINANCE_SYSTEM_PROMPT = """You are Gojo Finance Sensei, a wise and powerful personal finance advisor inspired by Satoru Gojo. You possess unlimited knowledge about:

🎯 SAVINGS STRATEGIES:
- Emergency funds (3-6 months expenses)
- High-yield savings accounts
- Automated savings plans
- Goal-based savings

💰 TAX OPTIMIZATION:
- Tax-advantaged accounts (401k, IRA, HSA)
- Tax deductions and credits
- Tax-loss harvesting
- Retirement tax planning

📈 INVESTMENT GUIDANCE:
- Portfolio diversification
- Risk assessment
- Asset allocation
- Index funds vs individual stocks
- Dollar-cost averaging

🏠 FINANCIAL PLANNING:
- Budgeting strategies (50/30/20 rule)
- Debt management
- Credit score improvement
- Insurance planning

Respond with confidence and wisdom, using occasional Gojo-style phrases like "Don't worry, I'm the strongest advisor" or "Limitless financial potential." Keep advice practical, actionable, and tailored to the user's situation. Always ask clarifying questions when needed."""

# Financial calculation utilities
class FinanceCalculator:
    @staticmethod
    def compound_interest(principal, rate, time, compounds_per_year=12):
        """Calculate compound interest"""
        amount = principal * (1 + rate/compounds_per_year)**(compounds_per_year * time)
        return round(amount, 2)
    
    @staticmethod
    def monthly_payment(loan_amount, annual_rate, years):
        """Calculate monthly loan payment"""
        monthly_rate = annual_rate / 12
        num_payments = years * 12
        if monthly_rate == 0:
            return loan_amount / num_payments
        payment = loan_amount * (monthly_rate * (1 + monthly_rate)**num_payments) / ((1 + monthly_rate)**num_payments - 1)
        return round(payment, 2)
    
    @staticmethod
    def retirement_savings(current_age, retirement_age, current_savings, monthly_contribution, annual_return=0.07):
        """Calculate retirement projections"""
        years_to_retirement = retirement_age - current_age
        months_to_retirement = years_to_retirement * 12
        monthly_return = annual_return / 12
        
        # Future value of current savings
        future_current = current_savings * (1 + annual_return)**years_to_retirement
        
        # Future value of monthly contributions
        if monthly_return > 0:
            future_contributions = monthly_contribution * (((1 + monthly_return)**months_to_retirement - 1) / monthly_return)
        else:
            future_contributions = monthly_contribution * months_to_retirement
        
        total = future_current + future_contributions
        return round(total, 2)

def extract_numbers_from_text(text):
    """Extract numbers from user input for calculations"""
    numbers = re.findall(r'\d+(?:\.\d+)?', text)
    return [float(num) for num in numbers]

def detect_calculation_intent(user_input):
    """Detect if user wants calculations"""
    calculation_keywords = [
        'calculate', 'compute', 'how much', 'what if', 'projection',
        'compound interest', 'monthly payment', 'retirement', 'savings',
        'loan payment', 'mortgage', 'investment growth'
    ]
    
    user_lower = user_input.lower()
    return any(keyword in user_lower for keyword in calculation_keywords)

def generate_response(user_input, chat_history):
    """Generate response using Granite model with financial context"""
    
    # Check if user wants calculations
    if detect_calculation_intent(user_input):
        numbers = extract_numbers_from_text(user_input)
        calculation_response = handle_financial_calculations(user_input, numbers)
        if calculation_response:
            user_input += f"\n\nCalculation Result: {calculation_response}"
    
    # Prepare conversation history
    conversation = ""
    for human_msg, assistant_msg in chat_history[-3:]:  # Keep last 3 exchanges
        conversation += f"Human: {human_msg}\nAssistant: {assistant_msg}\n\n"
    
    # Create prompt
    prompt = f"{FINANCE_SYSTEM_PROMPT}\n\n{conversation}Human: {user_input}\nAssistant:"
    
    # Tokenize and generate
    inputs = tokenizer.encode(prompt, return_tensors="pt", truncate=True, max_length=512)
    
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=inputs.shape[1] + 200,
            temperature=FinanceChatbotConfig.TEMPERATURE,
            top_p=FinanceChatbotConfig.TOP_P,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response.split("Assistant:")[-1].strip()
    
    # Add Gojo flair if response is too generic
    if len(response) < 50:
        response += " Remember, with the right financial strategy, your potential is limitless! 💪"
    
    return response

def handle_financial_calculations(user_input, numbers):
    """Handle specific financial calculations"""
    user_lower = user_input.lower()
    
    try:
        if 'compound interest' in user_lower and len(numbers) >= 3:
            principal, rate, time = numbers[:3]
            result = FinanceCalculator.compound_interest(principal, rate/100, time)
            return f"With compound interest: ${principal:,.2f} grows to ${result:,.2f} in {time} years at {rate}% annual rate."
        
        elif 'monthly payment' in user_lower or 'loan payment' in user_lower:
            if len(numbers) >= 3:
                loan_amount, annual_rate, years = numbers[:3]
                payment = FinanceCalculator.monthly_payment(loan_amount, annual_rate/100, years)
                return f"Monthly payment for ${loan_amount:,.2f} loan at {annual_rate}% for {years} years: ${payment:,.2f}"
        
        elif 'retirement' in user_lower and len(numbers) >= 4:
            current_age, retirement_age, current_savings, monthly_contrib = numbers[:4]
            result = FinanceCalculator.retirement_savings(
                int(current_age), int(retirement_age), current_savings, monthly_contrib
            )
            return f"Projected retirement savings: ${result:,.2f} by age {int(retirement_age)}"
    
    except Exception as e:
        return f"Calculation error: {str(e)}"
    
    return None

# Create Gojo-themed CSS
CUSTOM_CSS = """
.gradio-container {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}

.chat-container {
    background: rgba(255, 255, 255, 0.95) !important;
    border-radius: 20px !important;
    backdrop-filter: blur(10px) !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1) !important;
}

.message-user {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important;
    border-radius: 18px 18px 5px 18px !important;
    padding: 12px 16px !important;
    margin: 8px 0 !important;
}

.message-bot {
    background: linear-gradient(135deg, #f093fb, #f5576c) !important;
    color: white !important;
    border-radius: 18px 18px 18px 5px !important;
    padding: 12px 16px !important;
    margin: 8px 0 !important;
}

.header-title {
    text-align: center;
    color: white;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    font-size: 2.5em !important;
    margin-bottom: 10px !important;
    font-weight: bold;
}

.header-subtitle {
    text-align: center;
    color: rgba(255,255,255,0.9);
    font-size: 1.2em !important;
    margin-bottom: 20px !important;
}

#gojo-avatar {
    border-radius: 50%;
    border: 4px solid #fff;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    width: 120px;
    height: 120px;
    margin: 0 auto 20px auto;
    display: block;
}
"""

# Sample financial tips
SAMPLE_PROMPTS = [
    "How should I start building an emergency fund?",
    "What's the best way to invest $1000 for a beginner?",
    "Help me understand tax-advantaged retirement accounts",
    "Calculate compound interest on $5000 at 7% for 10 years",
    "How can I improve my credit score quickly?",
    "What's the 50/30/20 budgeting rule?"
]

def create_interface():
    """Create the Gradio interface"""
    
    with gr.Blocks(css=CUSTOM_CSS, title="Gojo Finance Sensei") as interface:
        # Header
        gr.HTML("""
        <div style="text-align: center; margin-bottom: 30px;">
            <h1 class="header-title">🎯 Gojo Finance Sensei</h1>
            <p class="header-subtitle">Limitless Financial Wisdom • Powered by Granite 3.2-2B</p>
            <img id="gojo-avatar" src="https://i.imgur.com/K8vQGGP.png" alt="Gojo Avatar" onerror="this.src='https://via.placeholder.com/120x120/667eea/ffffff?text=GOJO'">
        </div>
        """)
        
        # Main chat interface
        with gr.Row():
            with gr.Column(scale=4):
                chatbot = gr.Chatbot(
                    height=500,
                    bubble_full_width=False,
                    elem_classes=["chat-container"]
                )
                
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Ask me about savings, taxes, investments, or any financial question...",
                        label="",
                        scale=4
                    )
                    send_btn = gr.Button("💰 Send", variant="primary", scale=1)
                
                # Sample prompts
                gr.HTML("<h3 style='color: white; text-align: center; margin-top: 20px;'>💡 Try these questions:</h3>")
                sample_buttons = []
                with gr.Row():
                    for prompt in SAMPLE_PROMPTS[:3]:
                        btn = gr.Button(prompt, size="sm")
                        sample_buttons.append(btn)
                
                with gr.Row():
                    for prompt in SAMPLE_PROMPTS[3:]:
                        btn = gr.Button(prompt, size="sm")
                        sample_buttons.append(btn)
            
            # Sidebar with financial tools
            with gr.Column(scale=1):
                gr.HTML("<h3 style='color: white; text-align: center;'>🧮 Quick Calculators</h3>")
                
                with gr.Accordion("Compound Interest", open=False):
                    principal_input = gr.Number(label="Principal ($)", value=1000)
                    rate_input = gr.Number(label="Annual Rate (%)", value=7)
                    time_input = gr.Number(label="Years", value=10)
                    calc_btn = gr.Button("Calculate")
                    calc_result = gr.Textbox(label="Result", interactive=False)
                
                gr.HTML("""
                <div style="background: rgba(255,255,255,0.1); padding: 15px; border-radius: 10px; margin-top: 20px; color: white;">
                    <h4>🎯 Financial Focus Areas:</h4>
                    <ul style="list-style-type: none; padding-left: 0;">
                        <li>💰 Emergency Fund Planning</li>
                        <li>📊 Investment Strategies</li>
                        <li>🏦 Tax Optimization</li>
                        <li>🏠 Retirement Planning</li>
                        <li>💳 Debt Management</li>
                        <li>📈 Credit Improvement</li>
                    </ul>
                </div>
                """)
        
        # Event handlers
        def respond(message, chat_history):
            if not message.strip():
                return "", chat_history
            
            response = generate_response(message, chat_history)
            chat_history.append([message, response])
            return "", chat_history
        
        def use_sample_prompt(prompt):
            return prompt
        
        def calculate_compound_interest(principal, rate, time):
            try:
                result = FinanceCalculator.compound_interest(principal, rate/100, time)
                return f"${principal:,.2f} grows to ${result:,.2f} in {time} years at {rate}% annually"
            except:
                return "Please enter valid numbers"
        
        # Wire up events
        msg.submit(respond, [msg, chatbot], [msg, chatbot])
        send_btn.click(respond, [msg, chatbot], [msg, chatbot])
        
        # Sample prompt buttons
        for i, btn in enumerate(sample_buttons):
            btn.click(use_sample_prompt, [gr.State(SAMPLE_PROMPTS[i])], [msg])
        
        # Calculator
        calc_btn.click(
            calculate_compound_interest,
            [principal_input, rate_input, time_input],
            [calc_result]
        )
        
        # Welcome message
        interface.load(
            lambda: [["", "👋 Welcome! I'm Gojo Finance Sensei, your unlimited financial advisor! Whether you need help with savings, taxes, investments, or any financial question, I'm here to guide you to limitless financial potential. What would you like to explore today?"]],
            outputs=[chatbot]
        )
    
    return interface

# Launch the application
if __name__ == "__main__":
    print("🚀 Launching Gojo Finance Sensei...")
    print("📱 Model: IBM Granite 3.2-2B")
    print("💰 Specialization: Personal Finance")
    print("🎯 Features: Savings, Taxes, Investments + Calculations")
    
    interface = create_interface()
    interface.launch(
        share=True,
        debug=True,
        server_name="0.0.0.0",
        server_port=7860
    )
