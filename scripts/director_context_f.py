"""Registered contextual F press; the supervisor judges the resulting image."""


def run(context):
    context.key("f", .08)
    context.wait(.7)
