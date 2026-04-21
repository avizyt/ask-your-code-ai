from package.helpers import build_message


def handle_request(user_name: str) -> str:
    return build_message(user_name)
