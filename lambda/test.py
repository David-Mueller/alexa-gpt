from lambda_function import generate_gpt_response
import sys

def invoke_generate_gpt_response(prompt):
    response = generate_gpt_response([], prompt)
    return response

if __name__ == "__main__":
    if len(sys.argv) > 1:
        user_message = ' '.join(sys.argv[1:])
        print(invoke_generate_gpt_response(user_message))
    else:
        print("Please provide a user message as an argument.")