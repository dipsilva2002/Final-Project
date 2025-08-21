from sqlalchemy import create_engine, text

engine = create_engine("sqlite:///data/olist.db", echo=False)

q = text("""
SELECT o.order_id, o.order_status, i.price, i.freight_value
FROM olist_orders o
JOIN olist_order_items i ON o.order_id = i.order_id
LIMIT 5;
""")

with engine.connect() as con:
    rows = con.execute(q).fetchall()

for r in rows:
    print(r)
