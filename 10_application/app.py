import os
import json
import pandas as pd
import plotly.express as px
import numpy as np
import streamlit as st
from datetime import date
from databricks import sql
from databricks.sdk import WorkspaceClient

st.set_page_config(page_title='Logistics Control Tower', page_icon='🚚', layout='wide')
st.markdown('''<style>
[data-testid="stMetric"] {background:#14243a;border:1px solid #29415e;border-radius:12px;padding:16px;}
[data-testid="stSidebar"] {background:#101d30;}
.block-container {padding-top:2rem;max-width:1600px;}
</style>''', unsafe_allow_html=True)
CAT = 'logistics_catalog'
TABLES = {'shipment_tracking','supplier_scorecard','inventory_health','daily_inventory_trends','warehouse_performance','transport_cost_analysis','carrier_performance','vehicle_performance','order_fulfillment'}

def workspace():
    return WorkspaceClient()

@st.cache_data(ttl=180, show_spinner=False)
def load(table):
    if table not in TABLES and table not in {'silver.vehicle_events','silver.products','silver.warehouses'}:
        raise ValueError('Unknown table')
    name = table if '.' in table else 'gold.' + table
    w = workspace()
    host = w.config.host.removeprefix('https://').rstrip('/')
    path = os.getenv('DATABRICKS_HTTP_PATH') or '/sql/1.0/warehouses/' + os.environ['DATABRICKS_WAREHOUSE_ID']
    with sql.connect(server_hostname=host,http_path=path,credentials_provider=lambda: w.config.authenticate) as conn:
        with conn.cursor() as cur:
            cur.execute(f'SELECT * FROM {CAT}.{name}')
            return cur.fetchall_arrow().to_pandas()

def data(table):
    try:
        return load(table)
    except Exception as exc:
        st.error(f'Cannot read {table}. Check warehouse configuration, table existence and app permissions. ({type(exc).__name__})')
        st.stop()

def num(df,col):
    return pd.to_numeric(df[col],errors='coerce') if col in df else pd.Series(float('nan'),index=df.index)

def total(df,col):
    return num(df,col).sum(min_count=1)

def fmt(v, money=False, pct=False):
    if pd.isna(v): return '—'
    return ('₹' if money else '') + (f'{v:,.1f}%' if pct else f'{v:,.0f}')

def rate(a,b): return 100*a/b if b else float('nan')

def metrics(items):
    for c,(label,value) in zip(st.columns(len(items)),items): c.metric(label,value)

def filters(df,cols,date=None,key=''):
    with st.expander('Filters',expanded=True):
        slots=st.columns(3)
        for i,col in enumerate(cols):
            if col not in df: continue
            options=sorted(df[col].dropna().astype(str).unique())
            selected=slots[i%3].multiselect(col.replace('_',' ').title(),options,key=f'{key}_{col}')
            if selected: df=df[df[col].astype(str).isin(selected)]
        if date and date in df:
            dates=pd.to_datetime(df[date],errors='coerce')
            if dates.notna().any():
                bounds=(dates.min().date(),dates.max().date())
                chosen=st.date_input('Date range',bounds,key=key+'_date')
                if isinstance(chosen,(list,tuple)) and len(chosen)==2:
                    df=df[dates.dt.date.between(*chosen)]
    st.caption(f'{len(df):,} matching records')
    return df

def table(df,key):
    visible=df[[c for c in df if not c.startswith('_')]]
    st.dataframe(visible,use_container_width=True,hide_index=True)
    st.download_button('Download CSV',visible.to_csv(index=False).encode(),key+'.csv','text/csv',key='dl_'+key)

def chart(fig): st.plotly_chart(fig,use_container_width=True)

def counts(df,col,title):
    if col in df and not df.empty:
        x=df[col].fillna('Unknown').value_counts().rename_axis(col).reset_index(name='count')
        chart(px.bar(x,x=col,y='count',title=title,color=col))

def bars(df,group,value,title,limit=15):
    if group in df and value in df and not df.empty:
        x=df.assign(_value=num(df,value)).groupby(group,dropna=False)['_value'].sum(min_count=1).nlargest(limit).reset_index()
        chart(px.bar(x,x='_value',y=group,orientation='h',title=title,labels={'_value':value.replace('_',' ').title()}))

def trend(df,date,value=None,title='Trend'):
    if date not in df or df.empty: return
    x=df.copy(); x['_date']=pd.to_datetime(x[date],errors='coerce').dt.to_period('M').dt.to_timestamp()
    if value: x['_value']=num(x,value); y=x.groupby('_date')['_value'].sum(min_count=1)
    else: y=x.groupby('_date').size()
    chart(px.line(y.reset_index(name='value'),x='_date',y='value',markers=True,title=title))

SHIP_FILTERS=['origin_region','destination_region','origin_city','destination_city','carrier_name','supplier_name','warehouse_name','shipment_status','shipping_priority']

def shipments():
    d=data('shipment_tracking').copy()
    status=d['shipment_status'].astype(str).str.lower()
    expected=pd.to_datetime(d['expected_delivery_date'],errors='coerce')
    actual=pd.to_datetime(d['actual_delivery_date'],errors='coerce')
    d['live_status']='Other / unknown'
    d.loc[status.eq('delivered') & actual.notna() & expected.notna() & actual.le(expected),'live_status']='On time'
    d.loc[status.eq('delivered') & actual.gt(expected),'live_status']='Delayed'
    d.loc[status.eq('in transit'),'live_status']='In transit'
    d.loc[status.eq('in transit') & expected.lt(pd.Timestamp.now(tz='Asia/Kolkata').normalize().tz_localize(None)),'live_status']='Overdue'
    d.loc[status.eq('failed'),'live_status']='Failed'; d.loc[status.eq('returned'),'live_status']='Returned'
    return d

def shipment_metrics(d):
    s=d.live_status.value_counts(); on=s.get('On time',0); late=s.get('Delayed',0)
    metrics([('Shipments',fmt(len(d))),('On-time rate',fmt(rate(on,on+late),pct=True)),('Delayed',fmt(late)),('Overdue',fmt(s.get('Overdue',0))),('Delivered rate',fmt(rate(d.shipment_status.astype(str).str.lower().eq('delivered').sum(),len(d)),pct=True))])

def overview():
    st.title('Executive Overview'); st.caption('Shipment filters affect shipment metrics only. Other panels show network-wide snapshots.')
    d=filters(shipments(),SHIP_FILTERS,'shipment_date','overview'); shipment_metrics(d)
    a,b=st.columns(2)
    with a: trend(d,'shipment_date',title='Monthly shipment volume')
    with b: counts(d,'live_status','Delivery outcomes')
    i=data('inventory_health'); c=data('transport_cost_analysis'); s=data('supplier_scorecard')
    st.subheader('Network-wide operational spotlight')
    critical=i[i.stock_status.isin(['Critical Stock','Out of Stock'])] if 'stock_status' in i else i.iloc[:0]
    risky=s[s.supplier_risk_level.eq('High')] if 'supplier_risk_level' in s else s.iloc[:0]
    metrics([('Inventory value',fmt(total(i,'inventory_value'),money=True)),('Transport spend',fmt(total(c,'total_transport_cost'),money=True)),('Critical / stockout pairs',fmt(len(critical))),('High-risk suppliers',fmt(len(risky)))])
    for label,frame in [('Overdue shipments (filtered)',d[d.live_status.eq('Overdue')]),('Critical inventory',critical),('High-risk suppliers',risky)]:
        with st.expander(f'{label} · {len(frame)}'): st.dataframe(frame,hide_index=True,use_container_width=True)
    if 'latest_event_timestamp' in d: st.caption(f'Missing tracking timestamps in selection: {d.latest_event_timestamp.isna().sum()}')

def tracking():
    st.title('Shipment Tracking'); d=filters(shipments(),SHIP_FILTERS,'shipment_date','tracking'); shipment_metrics(d)
    q=st.text_input('Search shipment or order ID').strip()
    if q: d=d[d.shipment_id.astype(str).str.contains(q,case=False,regex=False)|d.order_id.astype(str).str.contains(q,case=False,regex=False)]
    table(d,'shipments')
    if not d.empty:
        sid=st.selectbox('Inspect shipment',d.shipment_id.unique()); r=d[d.shipment_id.eq(sid)].iloc[0]
        st.subheader(f'{r.get("origin_city","—")} → {r.get("destination_city","—")}')
        metrics([('Status',str(r.live_status)),('Expected',str(r.get('expected_delivery_date','—'))[:10]),('Carrier',str(r.get('carrier_name','—')))])
        st.subheader('Tracking event history'); e=data('silver.vehicle_events'); e=e[e.shipment_id.eq(sid)].sort_values('event_timestamp',ascending=False); table(e,'events')

def delivery():
    st.title('Delivery Performance'); d=filters(shipments(),SHIP_FILTERS,'shipment_date','delivery'); shipment_metrics(d)
    a,b=st.columns(2)
    with a: counts(d,'live_status','Delivery outcomes')
    with b: trend(d[d.live_status.eq('Delayed')],'shipment_date',title='Delayed shipments by dispatch month')
    for col in ['destination_region','carrier_name','route']:
        if col not in d: continue
        eligible=d[d.live_status.isin(['On time','Delayed'])].assign(delayed=lambda x:x.live_status.eq('Delayed').astype(int))
        x=eligible.groupby(col).delayed.agg(['sum','count']).reset_index(); x=x[x['count']>=5]; x['delay_rate']=100*x['sum']/x['count']
        if not x.empty: chart(px.bar(x.nlargest(15,'delay_rate'),x=col,y='delay_rate',hover_data=['count'],title=f'Delay rate by {col} (minimum 5 deliveries)'))
    table(d[d.live_status.isin(['Delayed','Overdue','Failed','Returned'])],'delivery_exceptions')

def suppliers():
    st.title('Supplier Performance'); d=filters(data('supplier_scorecard'),['supplier_region','supplier_city','supplier_type','supplier_name','contract_status','supplier_risk_level','performance_category'],key='supplier')
    metrics([('Suppliers',fmt(len(d))),('Shipments',fmt(total(d,'total_shipments'))),('On-time rate',fmt(rate(total(d,'on_time_shipments'),total(d,'delivered_shipments')),pct=True))])
    a,b=st.columns(2)
    with a: counts(d,'supplier_risk_level','Supplier risk')
    with b: counts(d,'contract_status','Contract status')
    bars(d,'supplier_name','delayed_shipments','Suppliers with most delayed shipments'); table(d,'suppliers')

def inventory():
    st.title('Warehouse & Inventory'); d=data('inventory_health'); p=data('silver.products'); w=data('silver.warehouses')
    for lookup,key,cols in [(p,'product_id',['category','product_category']),(w,'warehouse_id',['warehouse_city','warehouse_region','city','region'])]:
        extra=[c for c in cols if c in lookup and c not in d]
        if extra: d=d.merge(lookup[[key]+extra].drop_duplicates(key),on=key,how='left',validate='many_to_one')
    d=filters(d,['warehouse_name','warehouse_city','warehouse_region','city','region','category','product_category','product_name','stock_status','replenishment_required'],key='inventory')
    metrics([('Stock value',fmt(total(d,'inventory_value'),money=True)),('Available units',fmt(total(d,'available_stock'))),('Reserved units',fmt(total(d,'reserved_qty'))),('Stockout pairs',fmt(d.stock_status.eq('Out of Stock').sum()))])
    a,b=st.columns(2)
    with a: counts(d,'stock_status','Stock health')
    with b: bars(d,'warehouse_name','inventory_value','Inventory value by warehouse')
    st.caption('Latest available snapshot per warehouse/product; not live physical stock.')
    table(d,'inventory'); st.subheader('Historical warehouse stock movement (independent filters)')
    h=filters(data('daily_inventory_trends'),['warehouse_name'],'snapshot_date','inventory_history')
    if not h.empty and 'snapshot_date' in h:
        h=h.assign(stock=num(h,'total_closing_stock')); x=h.groupby('snapshot_date').stock.sum(min_count=1).reset_index(); chart(px.line(x,x='snapshot_date',y='stock',title='Daily closing stock — recorded snapshots'))
    table(h,'inventory_history')

def costs():
    st.title('Transportation Costs'); d=filters(data('transport_cost_analysis'),['carrier_name','carrier_type','origin_city','destination_city','route'],'cost_month','cost')
    spend=total(d,'total_transport_cost'); km=total(d,'total_distance_km')
    metrics([('Total cost',fmt(spend,money=True)),('Fuel cost',fmt(total(d,'total_fuel_cost'),money=True)),('Cost/km',fmt(spend/km if km else float('nan'),money=True))])
    trend(d,'cost_month','total_transport_cost','Monthly transport expenditure'); bars(d,'route','total_transport_cost','Highest spend routes')
    parts={c:total(d,c) for c in ['total_fuel_cost','total_toll_cost','total_labor_cost','total_handling_cost','total_additional_cost'] if c in d}
    if parts: chart(px.pie(names=list(parts),values=list(parts.values()),title='Cost composition'))
    table(d,'costs')

def fleet():
    st.title('Fleet & Carriers'); d=filters(data('carrier_performance'),['carrier_name','carrier_type'],key='carrier'); bars(d,'carrier_name','delayed_shipments','Carrier delays'); table(d,'carriers')
    st.subheader('Vehicle operations (independent filters)'); v=filters(data('vehicle_performance'),['carrier_name','vehicle_type','fuel_type','operational_risk'],key='vehicle')
    metrics([('Vehicles',fmt(len(v))),('Breakdowns',fmt(total(v,'breakdown_events'))),('Exceptions',fmt(total(v,'exception_events')))])
    counts(v,'operational_risk','Vehicle operational risk'); table(v,'vehicles')

def orders():
    st.title('Order Fulfillment'); d=filters(data('order_fulfillment'),['shipping_region','shipping_city','warehouse_name','order_priority','fulfillment_status','order_delay_status'],'order_date','orders')
    metrics([('Orders',fmt(len(d))),('Order value',fmt(total(d,'total_order_value'),money=True)),('Overdue orders',fmt(d.order_delay_status.eq('Overdue').sum()))]); counts(d,'fulfillment_status','Fulfillment status'); trend(d,'order_date',title='Order volume')
    q=st.text_input('Search order ID'); table(d[d.order_id.astype(str).str.contains(q,case=False,regex=False)] if q else d,'orders')

def invoke(endpoint,payload):
    return workspace().api_client.do('POST',f'/serving-endpoints/{endpoint}/invocations',body=payload)

ML_ENDPOINT = os.getenv(
    "ML_ENDPOINT",
    "shipment-delay-endpoint"
)

ML_FEATURES = [
    "distance_km",
    "estimated_transit_hours",
    "capacity_kg",
    "warehouse_capacity",
    "total_order_value",
    "total_order_quantity",
    "unique_products",
    "total_order_items",
    "order_supplier_count",
    "order_items_missing",
    "order_processing_days",
    "required_delivery_days",
    "delivery_schedule_slack",
    "required_avg_speed_kmph",
    "same_city_delivery",
    "same_region_delivery",
    "is_weekend",
    "carrier_id",
    "carrier_type",
    "origin_region",
    "destination_region",
    "delivery_type",
    "shipping_priority",
    "supplier_type",
    "supplier_region",
    "vehicle_type",
    "fuel_type",
    "order_priority",
    "shipment_month",
    "shipment_day_of_week"
]

ML_NUMERICAL_FEATURES = ML_FEATURES[:17]
ML_CATEGORICAL_FEATURES = ML_FEATURES[17:]

def predict_shipment_delay(features):

    missing = [
        col for col in ML_FEATURES
        if col not in features
    ]

    if missing:
        raise ValueError(
            f"Missing ML features: {missing}"
        )

    values = []

    for col in ML_FEATURES:

        value = features[col]

        if pd.isna(value):
            values.append(None)

        elif col in ML_NUMERICAL_FEATURES:
            values.append(float(value))

        else:
            values.append(str(value))

    payload = {
        "dataframe_split": {
            "columns": ML_FEATURES,
            "data": [values]
        }
    }

    result = invoke(ML_ENDPOINT, payload)

    predictions = result.get("predictions", [])

    if not predictions:
        raise ValueError(
            "No prediction returned by ML endpoint"
        )

    prediction = predictions[0]

    return {
        "predicted_is_delayed": int(
            prediction["predicted_is_delayed"]
        ),
        "delay_probability_score": float(
            prediction["delay_probability_score"]
        ),
        "predicted_status": prediction["predicted_status"]
    }

def prepare_ml_features(shipment_id):

    shipment_id = shipment_id.strip().upper()

    query = """
    WITH order_aggregates AS (

        SELECT
            order_id,
            SUM(quantity) AS total_order_quantity,
            COUNT(DISTINCT product_id) AS unique_products,
            COUNT(order_item_id) AS total_order_items,
            COUNT(DISTINCT supplier_id) AS order_supplier_count

        FROM logistics_catalog.silver.order_items

        WHERE order_id IN (
            SELECT order_id
            FROM logistics_catalog.silver.shipments
            WHERE shipment_id = ?
        )

        GROUP BY order_id
    )

    SELECT

        CAST(s.distance_km AS DOUBLE)
            AS distance_km,

        CAST(s.estimated_transit_hours AS DOUBLE)
            AS estimated_transit_hours,

        CAST(v.capacity_kg AS DOUBLE)
            AS capacity_kg,

        CAST(w.storage_capacity AS DOUBLE)
            AS warehouse_capacity,

        CAST(o.total_order_value AS DOUBLE)
            AS total_order_value,

        a.total_order_quantity,

        a.unique_products,

        a.total_order_items,

        a.order_supplier_count,

        CASE
            WHEN a.total_order_quantity IS NULL
              OR a.unique_products IS NULL
              OR a.total_order_items IS NULL
              OR a.order_supplier_count IS NULL
            THEN 1
            ELSE 0
        END AS order_items_missing,

        DATEDIFF(
            s.shipment_date,
            o.order_date
        ) AS order_processing_days,

        DATEDIFF(
            o.required_delivery_date,
            s.shipment_date
        ) AS required_delivery_days,

        DATEDIFF(
            o.required_delivery_date,
            s.expected_delivery_date
        ) AS delivery_schedule_slack,

        CASE
            WHEN s.estimated_transit_hours > 0
            THEN s.distance_km / s.estimated_transit_hours
            ELSE NULL
        END AS required_avg_speed_kmph,

        CASE
            WHEN s.origin_city = s.destination_city
            THEN 1
            ELSE 0
        END AS same_city_delivery,

        CASE
            WHEN s.origin_region = s.destination_region
            THEN 1
            ELSE 0
        END AS same_region_delivery,

        CASE
            WHEN DAYOFWEEK(s.shipment_date) IN (1, 7)
            THEN 1
            ELSE 0
        END AS is_weekend,

        s.carrier_id,

        c.carrier_type,

        s.origin_region,

        s.destination_region,

        s.delivery_type,

        s.shipping_priority,

        sup.supplier_type,

        sup.region AS supplier_region,

        v.vehicle_type,

        v.fuel_type,

        o.order_priority,

        MONTH(s.shipment_date)
            AS shipment_month,

        DAYOFWEEK(s.shipment_date)
            AS shipment_day_of_week

    FROM logistics_catalog.silver.shipments s

    LEFT JOIN logistics_catalog.silver.orders o
        ON s.order_id = o.order_id

    LEFT JOIN logistics_catalog.silver.suppliers sup
        ON s.supplier_id = sup.supplier_id

    LEFT JOIN logistics_catalog.silver.carriers c
        ON s.carrier_id = c.carrier_id

    LEFT JOIN logistics_catalog.silver.vehicles v
        ON s.vehicle_id = v.vehicle_id

    LEFT JOIN logistics_catalog.silver.warehouses w
        ON s.warehouse_id = w.warehouse_id

    LEFT JOIN order_aggregates a
        ON s.order_id = a.order_id

    WHERE s.shipment_id = ?

      AND s.shipment_status = 'In Transit'

      AND s.shipment_date IS NOT NULL

      AND o.order_date IS NOT NULL

      AND o.required_delivery_date IS NOT NULL

      AND s.expected_delivery_date IS NOT NULL

      AND o.order_date <= s.shipment_date

      AND s.expected_delivery_date >= s.shipment_date

      AND s.distance_km > 0

      AND s.estimated_transit_hours > 0
    """

    warehouse_id = os.getenv("DATABRICKS_WAREHOUSE_ID")

    if not warehouse_id:
        raise ValueError(
            "DATABRICKS_WAREHOUSE_ID is not configured"
        )

    config = workspace().config

    with sql.connect(
        server_hostname=config.host.replace(
            "https://", ""
        ).rstrip("/"),

        http_path=f"/sql/1.0/warehouses/{warehouse_id}",

        credentials_provider=lambda: config.authenticate

    ) as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                query,
                [shipment_id, shipment_id]
            )

            rows = cursor.fetchall()

            columns = [
                column[0]
                for column in cursor.description
            ]

    if len(rows) == 0:

        raise ValueError(
            "Shipment not found, inactive, "
            "or contains invalid essential data."
        )

    if len(rows) > 1:

        raise ValueError(
            "Duplicate shipment records found."
        )

    features = dict(zip(columns, rows[0]))

    missing = [
        col for col in ML_FEATURES
        if col not in features
    ]

    if missing:
        raise ValueError(
            f"Missing ML features: {missing}"
        )

    return {
        col: features[col]
        for col in ML_FEATURES
    }

def classify_shipment_risk(score):

    score = float(score)

    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid delay score")

    if score < 0.30:

        return {
            "risk_level": "Low",
            "review_priority": 3,
            "recommended_action":
                "Continue routine shipment monitoring",
            "color": "#16a34a"
        }

    elif score < 0.60:

        return {
            "risk_level": "Medium",
            "review_priority": 2,
            "recommended_action":
                "Monitor tracking updates and review ETA",
            "color": "#ca8a04"
        }

    else:

        return {
            "risk_level": "High",
            "review_priority": 1,
            "recommended_action":
                "Prioritize for manual review and assess "
                "possible escalation requirements",
            "color": "#dc2626"
        }

def delay_prediction_page():

    st.title("Shipment Delay Prediction")

    st.markdown(
        "Predict shipment delivery delays using "
        "our deployed machine learning model."
    )

    st.divider()

    # =====================================================
    # LOAD ACTIVE SHIPMENTS
    # =====================================================

    d = shipments()

    active = d[
        d.shipment_status.astype(str)
        .str.lower()
        .eq("in transit")
    ].copy()

    if active.empty:

        st.warning("No active shipments available.")
        return

    # =====================================================
    # OVERVIEW
    # =====================================================

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Active Shipments",
        len(active)
    )

    col2.metric(
        "ML Input Features",
        len(ML_FEATURES)
    )

    col3.metric(
        "Model",
        "Gradient Boosting"
    )

    st.divider()

    # =====================================================
    # SHIPMENT SELECTION
    # =====================================================

    st.subheader("Select Shipment")

    sid = st.selectbox(
        "Shipment ID",
        sorted(active.shipment_id.unique()),
        key="ml_shipment_selector"
    )

    r = active[
        active.shipment_id.eq(sid)
    ].iloc[0]

    # =====================================================
    # SHIPMENT DETAILS
    # =====================================================

    st.subheader("Shipment Information")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Origin",
        str(r.get("origin_city", "N/A"))
    )

    c2.metric(
        "Destination",
        str(r.get("destination_city", "N/A"))
    )

    c3.metric(
        "Priority",
        str(r.get("shipping_priority", "N/A"))
    )

    fields = {
        "shipment_id": "Shipment ID",
        "shipment_status": "Shipment Status",
        "carrier_name": "Carrier",
        "supplier_name": "Supplier",
        "warehouse_name": "Warehouse",
        "distance_km": "Distance (km)",
        "delivery_type": "Delivery Type",
        "shipment_date": "Shipment Date",
        "expected_delivery_date": "Expected Delivery"
    }

    details = pd.DataFrame([
        {
            "Field": label,
            "Value": str(r.get(field, "N/A"))
        }
        for field, label in fields.items()
    ])

    st.dataframe(
        details,
        hide_index=True,
        use_container_width=True
    )

    # =====================================================
    # CURRENT OVERDUE STATUS
    # =====================================================

    expected_date = pd.to_datetime(
        r.get("expected_delivery_date"),
        errors="coerce"
    )

    if pd.notna(expected_date):

        overdue_days = (
            date.today() - expected_date.date()
        ).days

        if overdue_days > 0:

            st.warning(
                f"This shipment is already "
                f"{overdue_days} day(s) past its "
                f"expected delivery date and is "
                f"still recorded as In Transit."
            )

    st.divider()

    # =====================================================
    # PREDICTION BUTTON
    # =====================================================

    st.subheader("AI Delay Prediction")

    st.caption(
        "The system automatically retrieves and prepares "
        "all 30 required ML features."
    )

    if st.button(
        "Predict Shipment Delay",
        type="primary",
        use_container_width=True,
        key="predict_delay_button"
    ):

        st.session_state.pop(
            "ml_prediction_result", None
        )

        try:

            with st.spinner(
                "Preparing features and predicting delay..."
            ):

                features = prepare_ml_features(sid)

                prediction = predict_shipment_delay(
                    features
                )

                score = prediction[
                    "delay_probability_score"
                ]

                risk = classify_shipment_risk(score)

                st.session_state["ml_prediction_result"] = {
                    "shipment_id": sid,
                    "features": features,
                    "prediction": prediction,
                    "risk": risk
                }

        except Exception as error:

            st.error("Unable to generate prediction.")

            with st.expander("Technical error details"):

                st.code(str(error))

    # =====================================================
    # DISPLAY PREDICTION
    # =====================================================

    result = st.session_state.get(
        "ml_prediction_result"
    )

    if not result or result["shipment_id"] != sid:

        return

    prediction = result["prediction"]
    risk = result["risk"]

    score = prediction["delay_probability_score"]

    predicted_status = prediction["predicted_status"]

    risk_level = risk["risk_level"]

    st.divider()

    st.subheader("Prediction Results")

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Delay Risk Score",
        f"{score:.2%}"
    )

    p2.metric(
        "Predicted Outcome",
        predicted_status
    )

    p3.metric(
        "Risk Level",
        risk_level
    )

    # =====================================================
    # RISK INDICATOR
    # =====================================================

    st.markdown("#### Delay Risk Indicator")

    st.progress(
        float(score),
        text=f"Model delay score: {score:.2%}"
    )

    t1, t2, t3 = st.columns(3)

    t1.success("Low: Below 30%")
    t2.warning("Medium: 30% to below 60%")
    t3.error("High: 60% and above")

    # =====================================================
    # RECOMMENDED ACTION
    # =====================================================

    st.subheader("Recommended Action")

    action = risk["recommended_action"]

    if risk_level == "Low":

        st.success(action)

    elif risk_level == "Medium":

        st.warning(action)

    else:

        st.error(action)

    st.metric(
        "Review Priority",
        risk["review_priority"],
        help="1 = Highest priority, 3 = Lowest priority"
    )

    # =====================================================
    # MODEL INPUT FEATURES
    # =====================================================

    with st.expander("View Model Input Features"):

        feature_df = pd.DataFrame([
            {
                "Feature": name,
                "Value": str(value),
                "Type": (
                    "Numerical"
                    if name in ML_NUMERICAL_FEATURES
                    else "Categorical"
                )
            }
            for name, value
            in result["features"].items()
        ])

        st.dataframe(
            feature_df,
            hide_index=True,
            use_container_width=True
        )

    # =====================================================
    # MODEL INFORMATION
    # =====================================================

    with st.expander("Model Information"):

        st.write({
            "Model": "Weighted Gradient Boosting",
            "Target": "is_delayed",
            "Input Features": len(ML_FEATURES),
            "Numerical Features": len(
                ML_NUMERICAL_FEATURES
            ),
            "Categorical Features": len(
                ML_CATEGORICAL_FEATURES
            ),
            "Serving Endpoint": ML_ENDPOINT,
            "Probability Calibrated": False,
            "Production Approved": False
        })

    # =====================================================
    # DOWNLOAD PREDICTION
    # =====================================================

    report = {
        "shipment_id": sid,
        "prediction": prediction,
        "risk_assessment": risk,
        "model_endpoint": ML_ENDPOINT,
        "probability_calibrated": False,
        "production_approved": False
    }

    st.download_button(
        label="Download Prediction Report",
        data=json.dumps(
            report,
            indent=4,
            default=str
        ),
        file_name=f"{sid}_delay_prediction.json",
        mime="application/json",
        use_container_width=True
    )

    st.caption(
        "This prediction is intended for capstone "
        "demonstration and decision support. "
        "The model score is not a calibrated probability. "
        "Actual shipment status and operational evidence "
        "should take precedence over model predictions."
    )

def assistant():
    st.title('Logistics Policy Assistant'); st.caption('Policy-grounded answers from the existing RAG service. Not live shipment analytics.')
    endpoint=os.getenv('RAG_ENDPOINT','logistics-rag-endpoint')
    if 'chat' not in st.session_state: st.session_state.chat=[]
    if st.button('Clear conversation'): st.session_state.chat=[]
    for role,message in st.session_state.chat:
        with st.chat_message(role): st.markdown(message)
    q=st.chat_input('Ask about logistics policies…')
    if q:
        st.session_state.chat.append(('user',q))
        with st.chat_message('user'): st.write(q)
        with st.chat_message('assistant'):
            try:
                with st.spinner('Retrieving policies…'):
                    result=invoke(endpoint,{'dataframe_records':[{'question':q}]})
                    answer=result.get('predictions',result) if isinstance(result,dict) else result
                    if isinstance(answer,list) and answer: answer=answer[0]
                    if isinstance(answer,str):
                        try: answer=json.loads(answer)
                        except ValueError: pass
                    if isinstance(answer,dict):
                        message=str(answer.get('answer',json.dumps(answer,default=str)))
                        sources=answer.get('citations',answer.get('sources'))
                        if sources: message+='\n\n**Sources:**\n'+json.dumps(sources,ensure_ascii=False,default=str)
                    else: message=str(answer)
                st.markdown(message); st.session_state.chat.append(('assistant',message))
            except Exception as exc: st.error(f'RAG request failed ({type(exc).__name__}). Verify endpoint access and request schema.')


def future(kind):
    st.title(kind); st.info('Integration pending — no model-generated results are available yet.')
    d=shipments(); active=d[d.shipment_status.astype(str).str.lower().eq('in transit')]
    if active.empty: st.warning('No active shipments available.'); return
    sid=st.selectbox('Select active shipment',active.shipment_id.unique()); r=active[active.shipment_id.eq(sid)].iloc[0]
    fields=['shipment_id','origin_city','destination_city','carrier_name','supplier_name','distance_km','shipping_priority','expected_delivery_date']
    st.dataframe(pd.DataFrame({'Field':[f for f in fields if f in r],'Value':[str(r[f]) for f in fields if f in r]}),hide_index=True)
    if kind=='Delay Prediction': 
        delay_prediction_page()
        return

    else:
        st.button('Generate risk report',disabled=True); st.write('Planned report: shipment context, delay probability, supplier/carrier performance, policy citations and recommended actions.')
        st.caption('Pending LangGraph agent endpoint and response contract.')

PAGES={'Executive Overview':overview,'Shipment Tracking':tracking,'Delivery Performance':delivery,'Supplier Performance':suppliers,'Warehouse & Inventory':inventory,'Transportation Costs':costs,'Fleet & Carriers':fleet,'Order Fulfillment':orders,'Logistics Assistant':assistant,'Delay Prediction':lambda:future('Delay Prediction'),'Shipment Risk Agent':lambda:future('Shipment Risk Agent')}
with st.sidebar:
    st.title('🚚 Logistics Control Tower'); st.caption('Intelligent Supply Chain Management')
    page=st.radio('Navigation',list(PAGES),label_visibility='collapsed')
    if st.button('Refresh data'): st.cache_data.clear(); st.rerun()
    st.caption('Databricks • Unity Catalog • INR')
PAGES[page]()
