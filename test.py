from schemas import TicketState, Ticket
from graph import graph

state = TicketState(
    ticket=Ticket(
        raw_text="I was charged twice for my last order, please refund immediately!",
        customer_sentiment="general",
        key_entities=[],
    )
)

result = graph.invoke(state)
print(result)