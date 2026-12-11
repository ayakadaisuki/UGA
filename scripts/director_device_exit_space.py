"""One guarded external exit for a visually confirmed device Space prompt."""
def run(context):
    context.key("space", 1.0)
    context.wait(0.7)
