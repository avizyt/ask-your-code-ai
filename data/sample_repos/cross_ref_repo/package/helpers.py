def format_name(name: str) -> str:
    return name.strip().title()


class Greeter:
    def greet(self, name: str) -> str:
        formatted = format_name(name)
        return f"Hello, {formatted}!"


def build_message(name: str) -> str:
    greeter = Greeter()
    return greeter.greet(name)
