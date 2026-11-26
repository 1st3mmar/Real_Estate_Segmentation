"""
Real Estate Segmentation - Streamlit app (bonus B2)

What it does
    1. The user describes a property (price, area, location, rooms, type, furnishing, amenities).
    2. The SAME preprocessing pipeline used for training transforms it (models/preprocessing_pipeline.pkl).
    3. The saved K-Means model (models/best_clustering_model.pkl) assigns it to the nearest segment.
    4. The app shows the segment name, its typical price / area / amenities, how the property compares,
       how close it is to the other segments, and the most similar real listings.

Run it with:   streamlit run app.py
No seller information is stored in, or shown by, this app.
"""
import sys
from pathlib import Path

import importlib

try:
    joblib = importlib.import_module("joblib")
except ModuleNotFoundError:
    try:
        joblib = importlib.import_module("sklearn.utils._joblib").joblib
    except (ModuleNotFoundError, AttributeError):
        joblib = importlib.import_module("sklearn.externals.joblib")

try:
    np = importlib.import_module("numpy")
except ModuleNotFoundError:
    raise RuntimeError("NumPy is required. Install it with: pip install numpy")

try:
    pd = importlib.import_module("pandas")
except ModuleNotFoundError:
    raise RuntimeError("pandas is required. Install it with: pip install pandas")

try:
    px = importlib.import_module("plotly.express")
    go = importlib.import_module("plotly.graph_objects")
except ModuleNotFoundError:
    raise RuntimeError("Plotly is required. Install it with: pip install plotly")

try:
    st = importlib.import_module("streamlit")
except ModuleNotFoundError:
    raise RuntimeError("Streamlit is required. Install it with: pip install streamlit")

try:
    sklearn_decomposition = importlib.import_module("sklearn.decomposition")
    sklearn_neighbors = importlib.import_module("sklearn.neighbors")
except ModuleNotFoundError:
    raise RuntimeError("scikit-learn is required. Install it with: pip install scikit-learn")

PCA = sklearn_decomposition.PCA
NearestNeighbors = sklearn_neighbors.NearestNeighbors

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.features import AMENITY_COLUMNS, AMENITY_NAMES, MODEL_FEATURES, add_model_features  # noqa: E402

SEGMENT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]     # same colours as the notebooks
UTILITIES = ["Electricity Meter", "Water Meter", "Natural Gas", "Landline"]

st.set_page_config(page_title="Real Estate Segmentation", page_icon="🏠", layout="wide")
st.markdown(
    """
    <style>
    .segment-card {border-left: 8px solid var(--seg); padding: 0.9rem 1.2rem; background: #f3f6f9;
                   border-radius: 6px; margin-bottom: 0.6rem;}
    .segment-card h2 {margin: 0 0 0.3rem 0; font-size: 1.6rem;}
    .segment-card p {margin: 0; color: #34495e;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading the saved model and data ...")
def load_artifacts():
    pipe = joblib.load(ROOT / "models" / "preprocessing_pipeline.pkl")
    model = joblib.load(ROOT / "models" / "best_clustering_model.pkl")
    profiles = pd.read_csv(ROOT / "outputs" / "cluster_profiles.csv", index_col="cluster_id")
    data = pd.read_csv(ROOT / "data" / "processed" / "properties_clustered.csv")
    X_all = pipe.transform(data[MODEL_FEATURES])
    pca = PCA(n_components=2, random_state=42).fit(X_all)
    own_distance = model.transform(X_all)[np.arange(len(X_all)), model.predict(X_all)]      # distance of each listing to its own centre
    return pipe, model, profiles, data, X_all, pca, float(np.quantile(own_distance, 0.95))


try:
    PIPE, MODEL, PROFILES, DATA, X_ALL, PCA2, DIST95 = load_artifacts()
except Exception as error:                                                   # missing or incompatible files
    st.error(
        "The saved model files could not be loaded. Run notebooks 03 to 05 once (they re-create the files in "
        "`models/`, `outputs/` and `data/processed/` with your library versions), then restart the app.\n\n"
        f"Technical detail: `{type(error).__name__}: {error}`"
    )
    st.stop()

PROPERTY_TYPES = list(PIPE.named_transformers_["cat"].categories_[0])
KEPT_AREAS = [a for a in PIPE.named_transformers_["cat"].categories_[1] if a != "Other"]   # areas the model knows by name
AREA_OPTIONS = DATA["area_name"].value_counts().index.tolist()                          # all areas, most frequent first
PALETTE = {int(c): SEGMENT_COLORS[int(c) % len(SEGMENT_COLORS)] for c in PROFILES.index}

# ----------------------------------------------------------------------------- example presets
EXAMPLES = {
    "Starter flat in Cairo": dict(price=3_200_000, area=80, location="Cairo", ptype="Apartment", beds=2, baths=1,
                                  furnished="No", amenities=["Security", "Balcony", "Elevator", "Electricity Meter", "Water Meter"]),
    "Spacious flat in Alexandria": dict(price=3_600_000, area=150, location="Alexandria", ptype="Apartment", beds=3, baths=2,
                                        furnished="No", amenities=["Balcony", "Electricity Meter", "Water Meter"]),
    "Compound flat with many amenities": dict(price=6_600_000, area=160, location="Sheikh Zayed", ptype="Apartment", beds=3, baths=2,
                                              furnished="No", amenities=["Security", "Balcony", "Covered Parking", "Pool", "Private Garden", "Pets Allowed",
                                                                         "Central A/C & heating", "Maids Room", "Built in Kitchen Appliances",
                                                                         "Electricity Meter", "Water Meter", "Natural Gas"]),
    "Compact flat in a premium area": dict(price=7_500_000, area=125, location="5th Settlement", ptype="Apartment", beds=2, baths=2,
                                           furnished="No", amenities=["Security", "Balcony", "Covered Parking", "Pets Allowed", "Electricity Meter",
                                                                      "Water Meter", "Natural Gas"]),
    "Family flat in a New Cairo compound": dict(price=8_500_000, area=175, location="5th Settlement", ptype="Apartment", beds=3, baths=3,
                                                furnished="No", amenities=["Security", "Balcony", "Covered Parking", "Electricity Meter", "Water Meter"]),
    "Large duplex": dict(price=14_000_000, area=270, location="Sheikh Zayed", ptype="Duplex", beds=4, baths=4,
                         furnished="No", amenities=["Security", "Balcony", "Covered Parking", "Private Garden", "Maids Room", "Central A/C & heating",
                                                    "Electricity Meter", "Water Meter"]),
}


def show_chart(fig):
    """st.plotly_chart that works in old and new Streamlit versions (use_container_width was replaced by width)."""
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


def show_table(frame, **kwargs):
    try:
        st.dataframe(frame, hide_index=True, width="stretch", **kwargs)
    except Exception:
        st.dataframe(frame, hide_index=True, use_container_width=True, **kwargs)


DEFAULTS = dict(price=8_500_000, area=175, location="5th Settlement" if "5th Settlement" in AREA_OPTIONS else AREA_OPTIONS[0],
                ptype="Apartment" if "Apartment" in PROPERTY_TYPES else PROPERTY_TYPES[0], beds=3, baths=3, furnished="No",
                amenities=["Security", "Balcony", "Covered Parking", "Electricity Meter", "Water Meter"], example="-")
for _key, _value in DEFAULTS.items():                      # widgets below read their start value from session_state
    st.session_state.setdefault(_key, _value)


def apply_example():
    chosen = st.session_state.get("example")
    if chosen in EXAMPLES:
        e = EXAMPLES[chosen]
        st.session_state.update(price=e["price"], area=e["area"], location=e["location"], ptype=e["ptype"], beds=e["beds"],
                                baths=e["baths"], furnished=e["furnished"], amenities=e["amenities"])


# ----------------------------------------------------------------------------- header + sidebar
st.title("🏠 Real Estate Segmentation")
st.caption("Unsupervised machine learning (K-Means, K = 6) on 4,827 Egyptian property listings. "
           "Describe a property and see which market segment it belongs to.")

with st.sidebar:
    st.header("About")
    st.write("The six segments were **discovered by the algorithm** (no labels were given) and named after their real "
             "characteristics in notebook 05.")
    with st.expander("How is a property assigned?"):
        st.markdown(
            "1. Your inputs become the same features used in training (`log(price)`, `log(area)`, rooms, amenity count, "
            "one-hot type and area, furnished flag).\n"
            "2. The **saved pipeline** imputes missing values and scales the numbers.\n"
            "3. The **saved K-Means model** picks the nearest segment centre.\n\n"
            "Segments *overlap* (silhouette ≈ 0.155), so a property close to two centres is a borderline case. "
            "The distance chart shows this."
        )
    st.info("Educational project. Prices are listing (asking) prices from one snapshot, not valuations. "
            "Seller information is never stored or displayed.")

# ----------------------------------------------------------------------------- input form
st.selectbox("Quick example (optional)", ["-"] + list(EXAMPLES), key="example", on_change=apply_example)

with st.form("property_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        price = st.number_input("Price (EGP)", min_value=200_000, max_value=100_000_000, step=100_000, key="price")
        area = st.number_input("Area (m²)", min_value=20, max_value=1_200, step=5, key="area")
        location = st.selectbox("Location (broad area)", AREA_OPTIONS, key="location",
                                help="Areas with fewer than 100 listings are treated as 'Other' by the model.")
    with c2:
        ptype = st.selectbox("Property type", PROPERTY_TYPES, key="ptype")
        beds = st.number_input("Bedrooms", min_value=1, max_value=10, step=1, key="beds")
        baths = st.number_input("Bathrooms", min_value=1, max_value=10, step=1, key="baths")
    with c3:
        furnished = st.selectbox("Furnishing status", ["No", "Yes", "Not specified"], key="furnished",
                                 help="'Not specified' is handled like the missing values of the training data (not assumed to be 'No').")
        amenities = st.multiselect("Amenities", AMENITY_NAMES, key="amenities",
                                   help="Leave empty if you do not know them: they are then treated as 'not specified', not as 'none'.")
    submitted = st.form_submit_button("Find the segment", type="primary")

# ----------------------------------------------------------------------------- prediction
if not submitted:
    st.info("Fill in the form (or choose a quick example) and press **Find the segment**.")
    st.stop()

row = pd.DataFrame([{
    "price": float(price), "area": float(area), "bedrooms": int(beds), "bathrooms": int(baths),
    "property_type": ptype, "area_name": location,
    "is_furnished": {"Yes": 1.0, "No": 0.0}.get(furnished, np.nan),
    "amenity_count": float(len(amenities)) if amenities else np.nan,
}])
features = add_model_features(row, KEPT_AREAS)                         # same code as in the notebooks
x_new = PIPE.transform(features[MODEL_FEATURES])                       # same fitted pipeline as in training
cid = int(MODEL.predict(x_new)[0])
distances = MODEL.transform(x_new)[0]
seg = PROFILES.loc[cid]
color = PALETTE[cid]

st.markdown(
    f"""<div class="segment-card" style="--seg:{color}">
        <p>Your property belongs to segment {cid}</p>
        <h2>{seg['cluster_name']}</h2>
        <p>{seg['description']}</p></div>""",
    unsafe_allow_html=True,
)

# ----- typical values of the segment
your_pps = price / area
st.subheader("What is typical in this segment?")
m1, m2, m3, m4, m5 = st.columns(5)
n_properties = int(float(np.asarray(seg["n_properties"]).reshape(-1)[0]))
m1.metric("Segment size", f"{n_properties:,}", f"{seg['share_pct']:.1f}% of listings", delta_color="off")
m2.metric("Average price", f"EGP {seg['avg_price'] / 1e6:.1f} M", f"median {seg['median_price'] / 1e6:.1f} M", delta_color="off")
m3.metric("Average area", f"{seg['avg_area']:.0f} m²", f"median {seg['median_area']:.0f} m²", delta_color="off")
m4.metric("Median price per m²", f"EGP {seg['median_price_per_sqm']:,.0f}")
m5.metric("Bedrooms / bathrooms", f"{seg['avg_bedrooms']:.1f} / {seg['avg_bathrooms']:.1f}", f"{seg['avg_amenity_count']:.1f} amenities", delta_color="off")

st.subheader("How does your property compare?")
k1, k2, k3 = st.columns(3)
k1.metric("Your price vs segment median", f"EGP {price / 1e6:.2f} M", f"{(price / seg['median_price'] - 1) * 100:+.0f}%", delta_color="off")
k2.metric("Your area vs segment median", f"{area:.0f} m²", f"{(area / seg['median_area'] - 1) * 100:+.0f}%", delta_color="off")
k3.metric("Your price per m² vs segment median", f"EGP {your_pps:,.0f}", f"{(your_pps / seg['median_price_per_sqm'] - 1) * 100:+.0f}%", delta_color="off")

# ----- amenities + distances
left, right = st.columns(2)
with left:
    st.subheader("Most common amenities in this segment")
    known = DATA[(DATA["cluster"] == cid) & DATA["amenity_count"].notna()]
    prevalence = (known[AMENITY_COLUMNS].mean() * 100).set_axis(AMENITY_NAMES).sort_values()
    bar_df = pd.DataFrame({"Amenity": prevalence.index, "% of listings in the segment": prevalence.values,
                           "You selected it": np.where(prevalence.index.isin(amenities), "yes", "no")})
    fig = px.bar(bar_df, x="% of listings in the segment", y="Amenity", orientation="h", color="You selected it",
                 color_discrete_map={"yes": color, "no": "#c9d3dc"}, height=430)
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="You selected it")
    show_chart(fig)
    top3 = ", ".join(f"{a} ({v:.0f}%)" for a, v in prevalence.drop(UTILITIES).sort_values(ascending=False).head(3).items())
    st.caption(f"Most frequent lifestyle amenities (utility connections excluded): {top3}. Based on {len(known):,} listings that state their amenities.")
with right:
    st.subheader("How close is it to each segment?")
    dist_df = pd.DataFrame({"Segment": [f"{c} · {PROFILES.loc[c, 'cluster_name']}" for c in PROFILES.index],
                            "Distance to the segment centre": distances.round(2), "id": PROFILES.index})
    dist_df["Closest"] = np.where(dist_df["id"] == cid, "assigned", "other")
    fig = px.bar(dist_df.sort_values("Distance to the segment centre", ascending=False), x="Distance to the segment centre", y="Segment",
                 orientation="h", color="Closest", color_discrete_map={"assigned": color, "other": "#c9d3dc"}, height=430)
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
    show_chart(fig)
    order = np.argsort(distances)
    gap = (distances[order[1]] - distances[order[0]]) / distances[order[0]]
    if gap < 0.10:
        st.warning(f"Borderline case: the distance to segment {order[1]} ({PROFILES.loc[order[1], 'cluster_name']}) is only {gap:.0%} larger "
                   f"than to the assigned segment.")
    else:
        st.success(f"Clear assignment: the next closest segment is {gap:.0%} farther away.")
    if distances[cid] > DIST95:
        st.warning(f"Unusual property: its distance to the segment centre ({distances[cid]:.2f}) is larger than for 95% of the training "
                   f"listings ({DIST95:.2f}). Treat the segment only as a rough guide.")

# ----- map + similar listings
st.subheader("Where is it on the market map?")
sample = np.random.RandomState(42).choice(len(DATA), size=min(2500, len(DATA)), replace=False)
P = PCA2.transform(X_ALL[sample])
map_df = pd.DataFrame({"PC1": P[:, 0], "PC2": P[:, 1],
                       "Segment": [f"{c} · {PROFILES.loc[c, 'cluster_name']}" for c in DATA["cluster"].to_numpy()[sample]],
                       "Price (EGP)": DATA["price"].to_numpy()[sample], "Area (m²)": DATA["area"].to_numpy()[sample]})
fig = px.scatter(map_df, x="PC1", y="PC2", color="Segment", opacity=0.5, height=520, hover_data={"PC1": False, "PC2": False, "Price (EGP)": ":,.0f", "Area (m²)": ":.0f"},
                 color_discrete_sequence=SEGMENT_COLORS, category_orders={"Segment": [f"{c} · {PROFILES.loc[c, 'cluster_name']}" for c in PROFILES.index]})
p_new = PCA2.transform(x_new)
fig.add_trace(go.Scatter(x=[p_new[0, 0]], y=[p_new[0, 1]], mode="markers", name="Your property",
                         marker=dict(symbol="star", size=24, color="black", line=dict(color="white", width=2))))
fig.update_traces(marker=dict(size=5), selector=dict(mode="markers", name=None))
fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_title="PC1 (mostly size)", yaxis_title="PC2 (mostly amenities)")
show_chart(fig)
st.caption("PCA is only a 2-D drawing of the 24 model columns (it keeps about 61% of the information). "
           "Segments overlap because the market is a continuum.")

st.subheader("Similar listings in the same segment")
members = np.where(DATA["cluster"].to_numpy() == cid)[0]
nn = NearestNeighbors(n_neighbors=min(5, len(members))).fit(X_ALL[members])
_, idx = nn.kneighbors(x_new)
similar = DATA.iloc[members[idx[0]]][["area_name", "compound_or_district", "property_type", "price", "area", "bedrooms", "bathrooms",
                                       "price_per_sqm", "amenity_count"]].copy()
similar.columns = ["Area", "Compound / district", "Type", "Price (EGP)", "Area (m²)", "Bedrooms", "Bathrooms", "EGP per m²", "Amenities"]
show_table(similar.reset_index(drop=True),
           column_config={"Price (EGP)": st.column_config.NumberColumn(format="%d"), "EGP per m²": st.column_config.NumberColumn(format="%d"),
                          "Amenities": st.column_config.NumberColumn(format="%.0f")})
st.caption("Listings are ranked by distance in the same 24-column feature space the model uses. No seller information is shown.")
