#!/usr/bin/env python3
"""Build a studio-grade Windows Power BI Project (PBIP: TMDL + PBIR) for:
  US Banking & FinTech Risk Monitor (2023-2026)
  Dataset: 462,295 Official CFPB Consumer Financial Complaints (2023-01-01 to 2026-12-11)
  Team: Group 3 (DSSC 5109 - Data Visualization, KBTU)
"""

import json
import os
import shutil
import uuid
import zipfile

BASE_DIR = os.environ.get("CFPB_BASE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")
REF_BASE_THEME = os.environ.get(
    "CFPB_BASE_THEME",
    os.path.join(BASE_DIR, "powerbi_project", "US_Banking_FinTech_Risk_Monitor.Report", "StaticResources", "SharedResources", "BaseThemes", "Fluent2-CY26SU11.json"),
)

PROJECT_NAME = "US_Banking_FinTech_Risk_Monitor"
DEFAULT_WIN_FOLDER = r"C:\CFPB_Risk_Monitor"
DL_OUT = os.environ.get("CFPB_DIST_DIR", os.path.join(BASE_DIR, "dist", "US_Banking_FinTech_Risk_Monitor_BI"))
ZIP_OUT = os.environ.get("CFPB_ZIP_OUT", os.path.join(BASE_DIR, "dist", "US_Banking_FinTech_Risk_Monitor_BI.zip"))

# Strict 60-30-10 Executive BI Color System
C_CANVAS = "#F4F6F9"
C_CARD = "#FFFFFF"
C_BORDER = "#E2E8F0"
C_INK = "#0F172A"
C_MUTED = "#475569"
C_PRIMARY = "#0F766E"     # Deep Institutional Teal (30% primary data)
C_PRIMARY_DARK = "#115E59"
C_MINT_SUB = "#CCFBF1"
C_MINT_META = "#99F6E4"
C_ALERT = "#DC2626"       # Semantic Crimson (Fraud / Risk / Breach)
C_AMBER = "#D97706"       # Warm Amber (FinTech / Monetary Relief)
C_BLUE = "#2563EB"        # Steel Blue (Prior Year / Secondary)
C_SLATE = "#334155"       # Neutral Dark Slate

CUSTOM_THEME_FILE = "CFPB_FinTech_ExecutiveTheme.json"
CUSTOM_THEME = {
    "name": "CFPB_FinTech_Executive",
    "dataColors": [
        "#0F766E",
        "#D97706",
        "#DC2626",
        "#2563EB",
        "#334155",
        "#059669",
        "#7C3AED",
        "#64748B",
    ],
    "background": "#FFFFFF",
    "foreground": "#0F172A",
    "tableAccent": "#0F766E",
    "good": "#059669",
    "neutral": "#D97706",
    "bad": "#DC2626",
    "textClasses": {
        "callout": {"fontFace": "Segoe UI Semibold", "color": "#0F172A"},
        "title": {"fontFace": "Segoe UI Semibold", "color": "#0F172A"},
        "header": {"fontFace": "Segoe UI Semibold", "color": "#0F172A"},
        "label": {"fontFace": "Segoe UI", "color": "#334155"},
    },
}

# Stable UUID helper (deterministic across runs)
def det_uuid(seed: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"cfpb.kbtu.group3.{seed}"))


def lit(val: str) -> dict:
    return {"expr": {"Literal": {"Value": val}}}


def solid(hex_color: str) -> dict:
    return {"solid": {"color": lit(f"'{hex_color}'")}}


def col_proj(entity: str, prop: str, active: bool = True, display: str | None = None) -> dict:
    p = {
        "field": {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}},
        "queryRef": f"{entity}.{prop}",
        "nativeQueryRef": display or prop,
    }
    if active is not None:
        p["active"] = active
    return p


def meas_proj(prop: str, entity: str = "_Measures", display: str | None = None) -> dict:
    return {
        "field": {"Measure": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}},
        "queryRef": f"{entity}.{prop}",
        "nativeQueryRef": display or prop,
    }


def sort_by_measure(prop: str, desc: bool = True, entity: str = "_Measures") -> dict:
    return {
        "sort": [
            {
                "field": {"Measure": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}},
                "direction": "Descending" if desc else "Ascending",
            }
        ],
        "isDefaultSort": True,
    }


def sort_by_col(entity: str, prop: str, desc: bool = False) -> dict:
    return {
        "sort": [
            {
                "field": {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}},
                "direction": "Descending" if desc else "Ascending",
            }
        ],
        "isDefaultSort": True,
    }


def not_blank_filter(name: str, entity: str, prop: str) -> dict:
    return {
        "name": name,
        "field": {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}},
        "type": "Advanced",
        "filter": {
            "Version": 2,
            "From": [{"Name": "t", "Entity": entity, "Type": 0}],
            "Where": [
                {
                    "Condition": {
                        "Not": {
                            "Expression": {
                                "Comparison": {
                                    "ComparisonKind": 0,
                                    "Left": {
                                        "Column": {
                                            "Expression": {"SourceRef": {"Source": "t"}},
                                            "Property": prop,
                                        }
                                    },
                                    "Right": {"Literal": {"Value": "null"}},
                                }
                            }
                        }
                    }
                }
            ],
        },
        "howCreated": "User",
    }


def exclude_value_filter(name: str, entity: str, prop: str, excluded_str: str) -> dict:
    return {
        "name": name,
        "field": {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}},
        "type": "Categorical",
        "filter": {
            "Version": 2,
            "From": [{"Name": "t", "Entity": entity, "Type": 0}],
            "Where": [
                {
                    "Condition": {
                        "Not": {
                            "Expression": {
                                "In": {
                                    "Expressions": [
                                        {
                                            "Column": {
                                                "Expression": {"SourceRef": {"Source": "t"}},
                                                "Property": prop,
                                            }
                                        }
                                    ],
                                    "Values": [[{"Literal": {"Value": f"'{excluded_str}'"}}]],
                                }
                            }
                        }
                    }
                }
            ],
        },
        "howCreated": "User",
    }


def std_vco(title: str | None = None, tooltip_page_id: str | None = None, show_border: bool = True, bg: str = C_CARD, title_size: int = 14) -> dict:
    vco = {
        "background": [{"properties": {"show": lit("true"), "color": solid(bg), "transparency": lit("0D")}}],
        "border": [
            {
                "properties": {
                    "show": lit("true" if show_border else "false"),
                    "color": solid(C_BORDER),
                    "radius": lit("8D"),
                }
            }
        ],
        "padding": [
            {
                "properties": {
                    "left": lit("12D"),
                    "right": lit("12D"),
                    "top": lit("10D"),
                    "bottom": lit("10D"),
                }
            }
        ],
        "subTitle": [{"properties": {"show": lit("false")}}],
    }
    if title:
        safe_title = title.replace("'", "''")
        vco["title"] = [
            {
                "properties": {
                    "show": lit("true"),
                    "text": lit(f"'{safe_title}'"),
                    "fontSize": lit(f"{title_size}D"),
                    "bold": lit("true"),
                    "titleWrap": lit("true"),
                    "fontColor": solid(C_INK),
                    "alignment": lit("'left'"),
                }
            }
        ]
    else:
        vco["title"] = [{"properties": {"show": lit("false")}}]
    if tooltip_page_id:
        vco["visualTooltip"] = [{"properties": {"section": lit(f"'{tooltip_page_id}'")}}]
    return vco


def wrap_visual(name: str, x: int, y: int, w: int, h: int, z: int, visual_body: dict, filters: list | None = None) -> dict:
    out = {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.15.0/schema.json",
        "name": name,
        "position": {"x": x, "y": y, "z": z, "height": h, "width": w, "tabOrder": z},
        "visual": visual_body,
    }
    if filters:
        out["filterConfig"] = {"filters": filters}
    return out


def make_header_box(name: str, title: str, subtitle: str, meta: str, x: int = 20, y: int = 20, w: int = 250, h: int = 118) -> dict:
    vco = std_vco(title=None, show_border=False, bg=C_PRIMARY)
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        100,
        {
            "visualType": "textbox",
            "drillFilterOtherVisuals": True,
            "objects": {
                "general": [
                    {
                        "properties": {
                            "paragraphs": [
                                {"textRuns": [{"value": title, "textStyle": {"fontWeight": "bold", "fontSize": "15pt", "color": "#ffffff"}}]},
                                {"textRuns": [{"value": subtitle, "textStyle": {"fontSize": "9.5pt", "color": C_MINT_SUB}}]},
                                {"textRuns": [{"value": meta, "textStyle": {"fontSize": "8.5pt", "color": C_MINT_META}}]},
                            ]
                        }
                    }
                ]
            },
            "visualContainerObjects": vco,
        },
    )


def make_slicer(name: str, entity: str, prop: str, header_text: str, x: int, y: int, w: int, h: int, z: int, horizontal: bool = False) -> dict:
    vco = std_vco(title=None)
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        z,
        {
            "visualType": "slicer",
            "drillFilterOtherVisuals": True,
            "query": {"queryState": {"Values": {"projections": [col_proj(entity, prop)]}}},
            "objects": {
                "data": [{"properties": {"mode": lit("'Basic'")}}],
                "general": [
                    {
                        "properties": {
                            "orientation": lit("1D" if horizontal else "0D"),
                            "responsive": lit("true"),
                        }
                    }
                ],
                "header": [
                    {
                        "properties": {
                            "show": lit("true"),
                            "text": lit(f"'{header_text}'"),
                            "fontColor": solid(C_INK),
                            "bold": lit("true"),
                            "textSize": lit("11D"),
                        }
                    }
                ],
                "items": [
                    {
                        "properties": {
                            "fontColor": solid(C_SLATE),
                            "textSize": lit("10D"),
                        }
                    }
                ],
            },
            "visualContainerObjects": vco,
        },
        filters=[not_blank_filter(f"nb_{name}", entity, prop)],
    )


def make_kpi_strip(name: str, measures: list[str], x: int = 286, y: int = 20, w: int = 1614, h: int = 118, z: int = 500, val_size: int = 24, lbl_size: int = 11) -> dict:
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        z,
        {
            "visualType": "cardVisual",
            "drillFilterOtherVisuals": True,
            "query": {"queryState": {"Data": {"projections": [meas_proj(m) for m in measures]}}},
            "objects": {
                "layout": [
                    {
                        "properties": {
                            "maxTiles": lit(f"{len(measures)}L"),
                            "cellPadding": lit("8D"),
                            "paddingUniform": lit("6D"),
                            "backgroundShow": lit("false"),
                        },
                        "selector": {"id": "default"},
                    }
                ],
                "value": [
                    {
                        "properties": {
                            "fontSize": lit(f"{val_size}D"),
                            "bold": lit("true"),
                            "fontColor": solid(C_INK),
                        },
                        "selector": {"id": "default"},
                    }
                ],
                "label": [
                    {
                        "properties": {
                            "fontSize": lit(f"{lbl_size}D"),
                            "fontColor": solid(C_MUTED),
                        },
                        "selector": {"id": "default"},
                    }
                ],
                "outline": [
                    {
                        "properties": {
                            "show": lit("true"),
                            "lineColor": solid(C_BORDER),
                        },
                        "selector": {"id": "default"},
                    }
                ],
            },
            "visualContainerObjects": std_vco(title=None),
        },
    )


def make_bar(name: str, entity: str, prop: str, measure: str, title: str, x: int, y: int, w: int, h: int, z: int, color: str = C_PRIMARY, tooltip_page: str | None = None, filters: list | None = None) -> dict:
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        z,
        {
            "visualType": "clusteredBarChart",
            "drillFilterOtherVisuals": True,
            "query": {
                "queryState": {
                    "Category": {"projections": [col_proj(entity, prop)]},
                    "Y": {"projections": [meas_proj(measure)]},
                },
                "sortDefinition": sort_by_measure(measure, desc=True),
            },
            "objects": {
                "dataPoint": [{"properties": {"fill": solid(color)}}],
                "labels": [
                    {
                        "properties": {
                            "show": lit("true"),
                            "fontSize": lit("10D"),
                            "color": solid(C_INK),
                        }
                    }
                ],
                "categoryAxis": [
                    {
                        "properties": {
                            "showAxisTitle": lit("false"),
                            "fontSize": lit("10.5D"),
                            "labelColor": solid(C_SLATE),
                        }
                    }
                ],
                "valueAxis": [
                    {
                        "properties": {
                            "show": lit("false"),
                            "showAxisTitle": lit("false"),
                        }
                    }
                ],
            },
            "visualContainerObjects": std_vco(title=title, tooltip_page_id=tooltip_page),
        },
        filters=filters,
    )


def make_combo(name: str, cat_entity: str, cat_prop: str, bar_meas: str, line_meas: str, title: str, x: int, y: int, w: int, h: int, z: int) -> dict:
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        z,
        {
            "visualType": "lineClusteredColumnComboChart",
            "drillFilterOtherVisuals": True,
            "query": {
                "queryState": {
                    "Category": {"projections": [col_proj(cat_entity, cat_prop)]},
                    "Y": {"projections": [meas_proj(bar_meas)]},
                    "Y2": {"projections": [meas_proj(line_meas)]},
                },
                "sortDefinition": sort_by_col(cat_entity, cat_prop, desc=False),
            },
            "objects": {
                "legend": [{"properties": {"show": lit("true"), "position": lit("'Top'")}}],
                "categoryAxis": [{"properties": {"showAxisTitle": lit("false"), "fontSize": lit("10D")}}],
                "valueAxis": [{"properties": {"showAxisTitle": lit("false"), "fontSize": lit("10D")}}],
            },
            "visualContainerObjects": std_vco(title=title),
        },
    )


def make_line(name: str, cat_entity: str, cat_prop: str, measures: list[str], title: str | None, x: int, y: int, w: int, h: int, z: int, show_legend: bool = True) -> dict:
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        z,
        {
            "visualType": "lineChart",
            "drillFilterOtherVisuals": True,
            "query": {
                "queryState": {
                    "Category": {"projections": [col_proj(cat_entity, cat_prop)]},
                    "Y": {"projections": [meas_proj(m) for m in measures]},
                },
                "sortDefinition": sort_by_col(cat_entity, cat_prop, desc=False),
            },
            "objects": {
                "legend": [{"properties": {"show": lit("true" if show_legend else "false"), "position": lit("'Top'")}}],
                "categoryAxis": [{"properties": {"showAxisTitle": lit("false"), "fontSize": lit("9.5D")}}],
                "valueAxis": [{"properties": {"showAxisTitle": lit("false"), "fontSize": lit("9.5D")}}],
            },
            "visualContainerObjects": std_vco(title=title),
        },
    )


def make_scatter(name: str, cat_entity: str, cat_prop: str, ser_entity: str, ser_prop: str, x_meas: str, y_meas: str, size_meas: str, title: str, x: int, y: int, w: int, h: int, z: int, tooltip_page: str | None = None) -> dict:
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        z,
        {
            "visualType": "scatterChart",
            "drillFilterOtherVisuals": True,
            "query": {
                "queryState": {
                    "Category": {"projections": [col_proj(cat_entity, cat_prop)]},
                    "Series": {"projections": [col_proj(ser_entity, ser_prop)]},
                    "X": {"projections": [meas_proj(x_meas)]},
                    "Y": {"projections": [meas_proj(y_meas)]},
                    "Size": {"projections": [meas_proj(size_meas)]},
                }
            },
            "objects": {
                "legend": [{"properties": {"show": lit("true"), "position": lit("'Top'")}}],
                "categoryLabels": [{"properties": {"show": lit("true"), "fontSize": lit("10D")}}],
                "categoryAxis": [{"properties": {"showAxisTitle": lit("true"), "fontSize": lit("10D")}}],
                "valueAxis": [{"properties": {"showAxisTitle": lit("true"), "fontSize": lit("10D")}}],
            },
            "visualContainerObjects": std_vco(title=title, tooltip_page_id=tooltip_page),
        },
    )


def make_treemap(name: str, grp_entity: str, grp_prop: str, det_entity: str, det_prop: str, val_meas: str, title: str, x: int, y: int, w: int, h: int, z: int) -> dict:
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        z,
        {
            "visualType": "treemap",
            "drillFilterOtherVisuals": True,
            "query": {
                "queryState": {
                    "Group": {"projections": [col_proj(grp_entity, grp_prop)]},
                    "Details": {"projections": [col_proj(det_entity, det_prop)]},
                    "Values": {"projections": [meas_proj(val_meas)]},
                }
            },
            "objects": {
                "legend": [{"properties": {"show": lit("true"), "position": lit("'Top'")}}],
                "labels": [{"properties": {"show": lit("true")}}],
            },
            "visualContainerObjects": std_vco(title=title),
        },
    )


def make_filled_map(name: str, loc_entity: str, loc_prop: str, ser_entity: str, ser_prop: str, tooltip_measures: list[str], title: str, x: int, y: int, w: int, h: int, z: int, tooltip_page: str | None = None, filters: list | None = None) -> dict:
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        z,
        {
            "visualType": "filledMap",
            "drillFilterOtherVisuals": True,
            "query": {
                "queryState": {
                    "Category": {"projections": [col_proj(loc_entity, loc_prop)]},
                    "Series": {"projections": [col_proj(ser_entity, ser_prop)]},
                    "Tooltips": {"projections": [meas_proj(m) for m in tooltip_measures]},
                }
            },
            "objects": {
                "legend": [{"properties": {"show": lit("true"), "position": lit("'Top'")}}],
            },
            "visualContainerObjects": std_vco(title=title, tooltip_page_id=tooltip_page),
        },
        filters=filters,
    )


def make_matrix(name: str, row_cols: list[tuple[str, str]], measures: list[str], title: str | None, x: int, y: int, w: int, h: int, z: int, sort_meas: str | None = None) -> dict:
    q = {
        "queryState": {
            "Rows": {"projections": [col_proj(e, p) for e, p in row_cols]},
            "Values": {"projections": [meas_proj(m) for m in measures]},
        }
    }
    if sort_meas:
        q["sortDefinition"] = sort_by_measure(sort_meas, desc=True)
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        z,
        {
            "visualType": "pivotTable",
            "drillFilterOtherVisuals": True,
            "query": q,
            "objects": {
                "grid": [{"properties": {"gridHorizontal": lit("true"), "gridVertical": lit("false"), "textSize": lit("10.5D")}}],
                "columnHeaders": [{"properties": {"fontColor": solid(C_INK), "bold": lit("true"), "backColor": solid("#F1F5F9")}}],
                "rowHeaders": [{"properties": {"fontColor": solid(C_INK), "bold": lit("true")}}],
                "values": [{"properties": {"fontColorPrimary": solid(C_SLATE), "backColorSecondary": solid("#F8FAFC")}}],
                "total": [{"properties": {"fontColor": solid(C_INK), "bold": lit("true"), "backColor": solid("#CCFBF1")}}],
            },
            "visualContainerObjects": std_vco(title=title),
        },
    )


def make_back_button(name: str, x: int = 20, y: int = 20, w: int = 110, h: int = 118) -> dict:
    vco = std_vco(title=None)
    vco["visualLink"] = [{"properties": {"show": lit("true"), "type": lit("'Back'")}}]
    return wrap_visual(
        name,
        x,
        y,
        w,
        h,
        100,
        {
            "visualType": "actionButton",
            "drillFilterOtherVisuals": True,
            "objects": {
                "icon": [{"properties": {"shapeType": lit("'back'")}, "selector": {"id": "default"}}],
                "text": [
                    {
                        "properties": {
                            "show": lit("true"),
                            "text": lit("'Back'"),
                            "fontSize": lit("12D"),
                            "bold": lit("true"),
                        },
                        "selector": {"id": "default"},
                    }
                ],
            },
            "visualContainerObjects": vco,
        },
    )


def standard_sidebar(prefix: str, page_title: str, page_sub: str) -> list[dict]:
    return [
        make_header_box(f"{prefix}01", page_title, page_sub, "Group 3 · CFPB 2023–2026"),
        make_slicer(f"{prefix}02", "DimDate", "Year", "Year", 20, 152, 250, 204, 200, horizontal=True),
        make_slicer(f"{prefix}03", "DimCompany", "InstitutionType", "Institution Type", 20, 370, 250, 218, 210),
        make_slicer(f"{prefix}04", "DimProduct", "ProductShort", "Product Line", 20, 602, 250, 238, 220),
        make_slicer(f"{prefix}05", "FactComplaints", "FraudCategory", "Dispute Classification", 20, 854, 250, 206, 230),
    ]


# ==================== SEMANTIC MODEL (TMDL) ====================

def build_semantic_model(mod_dir: str) -> None:
    def_dir = os.path.join(mod_dir, "definition")
    tables_dir = os.path.join(def_dir, "tables")
    cult_dir = os.path.join(def_dir, "cultures")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(cult_dir, exist_ok=True)

    # definition.pbism
    with open(os.path.join(mod_dir, "definition.pbism"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"version": "4.2", "settings": {}}, f, indent=2)

    # database.tmdl
    with open(os.path.join(def_dir, "database.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write("database\n\tcompatibilityLevel: 1606\n\n")

    # model.tmdl
    model_tmdl = """model Model
\tculture: en-US
\tdefaultPowerBIDataSourceVersion: powerBI_V3
\tdiscourageImplicitMeasures
\tsourceQueryCulture: en-US
\tvalueFilterBehavior: independent
\tdataAccessOptions
\t\tlegacyRedirects
\t\treturnErrorValuesAsNull

annotation __PBI_TimeIntelligenceEnabled = 1

annotation PBI_QueryOrder = ["DataFolderPath","FactComplaints","DimCompany","DimProduct","DimState","_Measures"]

annotation PBI_ProTooling = ["DevMode"]

ref table FactComplaints
ref table DimDate
ref table DimCompany
ref table DimProduct
ref table DimState
ref table _Measures

ref cultureInfo en-US
"""
    with open(os.path.join(def_dir, "model.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(model_tmdl)

    # cultures/en-US.tmdl
    with open(os.path.join(cult_dir, "en-US.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(
            'cultureInfo en-US\n\n\tlinguisticMetadata =\n\t\t\t{\n\t\t\t  "Version": "4.1.0",\n\t\t\t  "Language": "en-US"\n\t\t\t}\n\t\tcontentType: json\n'
        )

    # expressions.tmdl (DataFolderPath parameter)
    expr_tmdl = f"""expression DataFolderPath = "{DEFAULT_WIN_FOLDER}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]
\tlineageTag: {det_uuid("param.DataFolderPath")}

\tannotation PBI_NavigationStepName = Navigation

\tannotation PBI_ResultType = Text
"""
    with open(os.path.join(def_dir, "expressions.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(expr_tmdl)

    # relationships.tmdl (Star Schema: 4 active + 1 inactive USERELATIONSHIP)
    rels_tmdl = f"""relationship {det_uuid("rel.date_received")}
\tfromColumn: FactComplaints.DateReceivedKey
\ttoColumn: DimDate.DateKey

relationship {det_uuid("rel.date_sent_inactive")}
\tisActive: false
\tfromColumn: FactComplaints.DateSentKey
\ttoColumn: DimDate.DateKey

relationship {det_uuid("rel.company")}
\tfromColumn: FactComplaints.Company
\ttoColumn: DimCompany.CompanyRaw

relationship {det_uuid("rel.product")}
\tfromColumn: FactComplaints.Product
\ttoColumn: DimProduct.ProductRaw

relationship {det_uuid("rel.state")}
\tfromColumn: FactComplaints.StateCode
\ttoColumn: DimState.StateCode
"""
    with open(os.path.join(def_dir, "relationships.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(rels_tmdl)

    # 1. FactComplaints.tmdl
    fact_tmdl = f"""table FactComplaints
\tlineageTag: {det_uuid("tbl.FactComplaints")}

\tcolumn ComplaintID
\t\tdataType: int64
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.fc.ComplaintID")}
\t\tsummarizeBy: none
\t\tsourceColumn: ComplaintID

\t\tannotation SummarizationSetBy = User

\tcolumn DateReceivedKey
\t\tdataType: int64
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.fc.DateReceivedKey")}
\t\tsummarizeBy: none
\t\tsourceColumn: DateReceivedKey

\t\tannotation SummarizationSetBy = User

\tcolumn DateSentKey
\t\tdataType: int64
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.fc.DateSentKey")}
\t\tsummarizeBy: none
\t\tsourceColumn: DateSentKey

\t\tannotation SummarizationSetBy = User

\tcolumn Company
\t\tdataType: string
\t\tisHidden
\t\tlineageTag: {det_uuid("col.fc.Company")}
\t\tsummarizeBy: none
\t\tsourceColumn: Company

\t\tannotation SummarizationSetBy = Automatic

\tcolumn Product
\t\tdataType: string
\t\tisHidden
\t\tlineageTag: {det_uuid("col.fc.Product")}
\t\tsummarizeBy: none
\t\tsourceColumn: Product

\t\tannotation SummarizationSetBy = Automatic

\tcolumn SubProduct
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.fc.SubProduct")}
\t\tsummarizeBy: none
\t\tsourceColumn: SubProduct

\t\tannotation SummarizationSetBy = Automatic

\tcolumn Issue
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.fc.Issue")}
\t\tsummarizeBy: none
\t\tsourceColumn: Issue

\t\tannotation SummarizationSetBy = Automatic

\tcolumn SubIssue
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.fc.SubIssue")}
\t\tsummarizeBy: none
\t\tsourceColumn: SubIssue

\t\tannotation SummarizationSetBy = Automatic

\tcolumn StateCode
\t\tdataType: string
\t\tisHidden
\t\tlineageTag: {det_uuid("col.fc.StateCode")}
\t\tsummarizeBy: none
\t\tsourceColumn: StateCode

\t\tannotation SummarizationSetBy = Automatic

\tcolumn ConsumerTag
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.fc.ConsumerTag")}
\t\tsummarizeBy: none
\t\tsourceColumn: ConsumerTag

\t\tannotation SummarizationSetBy = Automatic

\tcolumn SubmittedVia
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.fc.SubmittedVia")}
\t\tsummarizeBy: none
\t\tsourceColumn: SubmittedVia

\t\tannotation SummarizationSetBy = Automatic

\tcolumn Outcome
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.fc.Outcome")}
\t\tsummarizeBy: none
\t\tsourceColumn: Outcome

\t\tannotation SummarizationSetBy = Automatic

\tcolumn TimelyResponse
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.fc.TimelyResponse")}
\t\tsummarizeBy: none
\t\tsourceColumn: TimelyResponse

\t\tannotation SummarizationSetBy = Automatic

\tcolumn FraudCategory
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.fc.FraudCategory")}
\t\tsummarizeBy: none
\t\tsourceColumn: FraudCategory

\t\tannotation SummarizationSetBy = Automatic

\tcolumn DispatchLagDays
\t\tdataType: int64
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.fc.DispatchLagDays")}
\t\tsummarizeBy: none
\t\tsourceColumn: DispatchLagDays

\t\tannotation SummarizationSetBy = User

\tcolumn IsTimelyFlag
\t\tdataType: int64
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.fc.IsTimelyFlag")}
\t\tsummarizeBy: none
\t\tsourceColumn: IsTimelyFlag

\t\tannotation SummarizationSetBy = User

\tcolumn IsMonetaryReliefFlag
\t\tdataType: int64
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.fc.IsMonetaryReliefFlag")}
\t\tsummarizeBy: none
\t\tsourceColumn: IsMonetaryReliefFlag

\t\tannotation SummarizationSetBy = User

\tcolumn IsNonMonetaryReliefFlag
\t\tdataType: int64
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.fc.IsNonMonetaryReliefFlag")}
\t\tsummarizeBy: none
\t\tsourceColumn: IsNonMonetaryReliefFlag

\t\tannotation SummarizationSetBy = User

\tcolumn IsFraudFlag
\t\tdataType: int64
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.fc.IsFraudFlag")}
\t\tsummarizeBy: none
\t\tsourceColumn: IsFraudFlag

\t\tannotation SummarizationSetBy = User

\tcolumn IsVulnerableFlag
\t\tdataType: int64
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.fc.IsVulnerableFlag")}
\t\tsummarizeBy: none
\t\tsourceColumn: IsVulnerableFlag

\t\tannotation SummarizationSetBy = User

\tpartition FactComplaints = m
\t\tmode: import
\t\tsource =
""" + r"""				let
				    ValidStates = {"AL","AK","AZ","AR","CA","CO","CT","DE","DC","FL","GA","HI","ID","IL","IN","IA","KS","KY","LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ","NM","NY","NC","ND","OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VT","VA","WA","WV","WI","WY","PR"},
				    Source = Csv.Document(File.Contents(Text.TrimEnd(DataFolderPath, "\") & "\data\cfpb_raw_complaints_2023_2026.csv"), [Delimiter=",", Columns=14, Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
				    #"Promoted Headers" = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
				    #"Parsed Dates" = Table.AddColumn(#"Promoted Headers", "DateReceived", each Date.FromText(Text.Start([Date received], 10), "en-US"), type date),
				    #"Parsed Sent Date" = Table.AddColumn(#"Parsed Dates", "DateSent", each Date.FromText(Text.Start([Date sent to company], 10), "en-US"), type date),
				    #"Added DateReceivedKey" = Table.AddColumn(#"Parsed Sent Date", "DateReceivedKey", each Date.Year([DateReceived]) * 10000 + Date.Month([DateReceived]) * 100 + Date.Day([DateReceived]), Int64.Type),
				    #"Added DateSentKey" = Table.AddColumn(#"Added DateReceivedKey", "DateSentKey", each Date.Year([DateSent]) * 10000 + Date.Month([DateSent]) * 100 + Date.Day([DateSent]), Int64.Type),
				    #"Added DispatchLagDays" = Table.AddColumn(#"Added DateSentKey", "DispatchLagDays", each List.Max({0, Duration.Days([DateSent] - [DateReceived])}), Int64.Type),
				    #"Cleaned StateCode" = Table.AddColumn(#"Added DispatchLagDays", "StateCode", each if List.Contains(ValidStates, [State]) then [State] else "OTHER", type text),
				    #"Cleaned ConsumerTag" = Table.AddColumn(#"Cleaned StateCode", "ConsumerTag", each if [Tags] = null or [Tags] = "" or [Tags] = "None" then "Standard Consumer" else [Tags], type text),
				    #"Added FraudFlag" = Table.AddColumn(#"Cleaned ConsumerTag", "IsFraudFlag", each let t = Text.Lower(Text.Combine({[Issue] ?? "", [#"Sub-issue"] ?? ""}, " ")) in if Text.Contains(t, "fraud") or Text.Contains(t, "scam") or Text.Contains(t, "unauthorized") or Text.Contains(t, "identity theft") or Text.Contains(t, "not authorized") or Text.Contains(t, "stolen") or Text.Contains(t, "phishing") or Text.Contains(t, "imposter") then 1 else 0, Int64.Type),
				    #"Added FraudCategory" = Table.AddColumn(#"Added FraudFlag", "FraudCategory", each if [IsFraudFlag] = 1 then "Fraud / Unauthorized" else "Non-Fraud Dispute", type text),
				    #"Added IsTimelyFlag" = Table.AddColumn(#"Added FraudCategory", "IsTimelyFlag", each if [#"Timely response?"] = "Yes" then 1 else 0, Int64.Type),
				    #"Added IsMonetaryReliefFlag" = Table.AddColumn(#"Added IsTimelyFlag", "IsMonetaryReliefFlag", each if [#"Company response to consumer"] = "Closed with monetary relief" then 1 else 0, Int64.Type),
				    #"Added IsNonMonetaryReliefFlag" = Table.AddColumn(#"Added IsMonetaryReliefFlag", "IsNonMonetaryReliefFlag", each if [#"Company response to consumer"] = "Closed with non-monetary relief" then 1 else 0, Int64.Type),
				    #"Added IsVulnerableFlag" = Table.AddColumn(#"Added IsNonMonetaryReliefFlag", "IsVulnerableFlag", each if [ConsumerTag] <> "Standard Consumer" then 1 else 0, Int64.Type),
				    #"Renamed Columns" = Table.RenameColumns(#"Added IsVulnerableFlag", {{"Complaint ID", "ComplaintID"}, {"Sub-product", "SubProduct"}, {"Sub-issue", "SubIssue"}, {"Submitted via", "SubmittedVia"}, {"Company response to consumer", "Outcome"}, {"Timely response?", "TimelyResponse"}}),
				    #"Selected Columns" = Table.SelectColumns(#"Renamed Columns", {"ComplaintID", "DateReceivedKey", "DateSentKey", "Company", "Product", "SubProduct", "Issue", "SubIssue", "StateCode", "ConsumerTag", "SubmittedVia", "Outcome", "TimelyResponse", "FraudCategory", "DispatchLagDays", "IsTimelyFlag", "IsMonetaryReliefFlag", "IsNonMonetaryReliefFlag", "IsFraudFlag", "IsVulnerableFlag"}),
				    #"Changed Types" = Table.TransformColumnTypes(#"Selected Columns", {{"ComplaintID", Int64.Type}, {"Company", type text}, {"Product", type text}, {"SubProduct", type text}, {"Issue", type text}, {"SubIssue", type text}, {"SubmittedVia", type text}, {"Outcome", type text}, {"TimelyResponse", type text}})
				in
				    #"Changed Types"

	annotation PBI_NavigationStepName = Navigation

	annotation PBI_ResultType = Table
"""
    with open(os.path.join(tables_dir, "FactComplaints.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(fact_tmdl)

    # 2. DimDate.tmdl (Calculated DAX Date Table marked as Time)
    dim_date_tmdl = f"""table DimDate
\tlineageTag: {det_uuid("tbl.DimDate")}
\tdataCategory: Time

\tcolumn Date
\t\tisKey
\t\tformatString: yyyy-mm-dd
\t\tlineageTag: {det_uuid("col.dd.Date")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [Date]

\t\tannotation SummarizationSetBy = Automatic

\tcolumn DateKey
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.dd.DateKey")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [DateKey]

\t\tannotation SummarizationSetBy = User

\tcolumn Year
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.dd.Year")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [Year]

\t\tannotation SummarizationSetBy = User

\tcolumn Quarter
\t\tlineageTag: {det_uuid("col.dd.Quarter")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [Quarter]
\t\tsortByColumn: QuarterNumber

\t\tannotation SummarizationSetBy = Automatic

\tcolumn QuarterNumber
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.dd.QuarterNumber")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [QuarterNumber]

\t\tannotation SummarizationSetBy = User

\tcolumn MonthNumber
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.dd.MonthNumber")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [MonthNumber]

\t\tannotation SummarizationSetBy = User

\tcolumn MonthName
\t\tlineageTag: {det_uuid("col.dd.MonthName")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [MonthName]
\t\tsortByColumn: MonthNumber

\t\tannotation SummarizationSetBy = Automatic

\tcolumn MonthShort
\t\tlineageTag: {det_uuid("col.dd.MonthShort")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [MonthShort]
\t\tsortByColumn: MonthNumber

\t\tannotation SummarizationSetBy = Automatic

\tcolumn YearMonth
\t\tlineageTag: {det_uuid("col.dd.YearMonth")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [YearMonth]
\t\tsortByColumn: YearMonthSort

\t\tannotation SummarizationSetBy = Automatic

\tcolumn YearMonthSort
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.dd.YearMonthSort")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [YearMonthSort]

\t\tannotation SummarizationSetBy = User

\tcolumn DayName
\t\tlineageTag: {det_uuid("col.dd.DayName")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [DayName]

\t\tannotation SummarizationSetBy = Automatic

\tcolumn IsWeekend
\t\tlineageTag: {det_uuid("col.dd.IsWeekend")}
\t\tsummarizeBy: none
\t\tisNameInferred
\t\tsourceColumn: [IsWeekend]

\t\tannotation SummarizationSetBy = Automatic

\thierarchy 'Calendar Hierarchy'
\t\tlineageTag: {det_uuid("hier.dd.Cal")}

\t\tlevel Year
\t\t\tlineageTag: {det_uuid("hier.dd.L1")}
\t\t\tcolumn: Year

\t\tlevel Quarter
\t\t\tlineageTag: {det_uuid("hier.dd.L2")}
\t\t\tcolumn: Quarter

\t\tlevel Month
\t\t\tlineageTag: {det_uuid("hier.dd.L3")}
\t\t\tcolumn: MonthName

\tpartition DimDate = calculated
\t\tmode: import
\t\tsource =
\t\t\t\tVAR BaseDates = CALENDAR ( DATE ( 2023, 1, 1 ), DATE ( 2026, 12, 31 ) )
\t\t\t\tRETURN
\t\t\t\tADDCOLUMNS (
\t\t\t\t    BaseDates,
\t\t\t\t    "DateKey", YEAR ( [Date] ) * 10000 + MONTH ( [Date] ) * 100 + DAY ( [Date] ),
\t\t\t\t    "Year", YEAR ( [Date] ),
\t\t\t\t    "Quarter", "Q" & QUARTER ( [Date] ),
\t\t\t\t    "QuarterNumber", QUARTER ( [Date] ),
\t\t\t\t    "MonthNumber", MONTH ( [Date] ),
\t\t\t\t    "MonthName", FORMAT ( [Date], "MMMM" ),
\t\t\t\t    "MonthShort", FORMAT ( [Date], "MMM" ),
\t\t\t\t    "YearMonth", FORMAT ( [Date], "YYYY-MM" ),
\t\t\t\t    "YearMonthSort", YEAR ( [Date] ) * 100 + MONTH ( [Date] ),
\t\t\t\t    "DayName", FORMAT ( [Date], "dddd" ),
\t\t\t\t    "IsWeekend", IF ( WEEKDAY ( [Date], 2 ) >= 6, "Weekend", "Weekday" )
\t\t\t\t)

\tannotation PBI_Id = {det_uuid("pbi.DimDate").replace("-", "")}
"""
    with open(os.path.join(tables_dir, "DimDate.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(dim_date_tmdl)

    # 3. DimCompany.tmdl
    dim_comp_tmdl = f"""table DimCompany
\tlineageTag: {det_uuid("tbl.DimCompany")}

\tcolumn CompanyRaw
\t\tdataType: string
\t\tisHidden
\t\tlineageTag: {det_uuid("col.dc.CompanyRaw")}
\t\tsummarizeBy: none
\t\tsourceColumn: CompanyRaw

\t\tannotation SummarizationSetBy = Automatic

\tcolumn CompanyName
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.dc.CompanyName")}
\t\tsummarizeBy: none
\t\tsourceColumn: CompanyName

\t\tannotation SummarizationSetBy = Automatic

\tcolumn InstitutionType
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.dc.InstitutionType")}
\t\tsummarizeBy: none
\t\tsourceColumn: InstitutionType

\t\tannotation SummarizationSetBy = Automatic

\tcolumn PeerGroup
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.dc.PeerGroup")}
\t\tsummarizeBy: none
\t\tsourceColumn: PeerGroup

\t\tannotation SummarizationSetBy = Automatic

\tcolumn HQState
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.dc.HQState")}
\t\tsummarizeBy: none
\t\tsourceColumn: HQState

\t\tannotation SummarizationSetBy = Automatic

\tpartition DimCompany = m
\t\tmode: import
\t\tsource =
""" + r"""				let
				    Source = Csv.Document(File.Contents(Text.TrimEnd(DataFolderPath, "\") & "\data\dim_companies_reference.csv"), [Delimiter=",", Columns=5, Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
				    #"Promoted Headers" = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
				    #"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers", {{"CompanyRaw", type text}, {"CompanyName", type text}, {"InstitutionType", type text}, {"PeerGroup", type text}, {"HQState", type text}})
				in
				    #"Changed Type"

	annotation PBI_NavigationStepName = Navigation

	annotation PBI_ResultType = Table
"""
    with open(os.path.join(tables_dir, "DimCompany.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(dim_comp_tmdl)

    # 4. DimProduct.tmdl
    dim_prod_tmdl = f"""table DimProduct
\tlineageTag: {det_uuid("tbl.DimProduct")}

\tcolumn ProductRaw
\t\tdataType: string
\t\tisHidden
\t\tlineageTag: {det_uuid("col.dp.ProductRaw")}
\t\tsummarizeBy: none
\t\tsourceColumn: ProductRaw

\t\tannotation SummarizationSetBy = Automatic

\tcolumn ProductShort
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.dp.ProductShort")}
\t\tsummarizeBy: none
\t\tsourceColumn: ProductShort
\t\tsortByColumn: SortOrder

\t\tannotation SummarizationSetBy = Automatic

\tcolumn ProductGroup
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.dp.ProductGroup")}
\t\tsummarizeBy: none
\t\tsourceColumn: ProductGroup

\t\tannotation SummarizationSetBy = Automatic

\tcolumn SortOrder
\t\tdataType: int64
\t\tisHidden
\t\tformatString: 0
\t\tlineageTag: {det_uuid("col.dp.SortOrder")}
\t\tsummarizeBy: none
\t\tsourceColumn: SortOrder

\t\tannotation SummarizationSetBy = User

\tpartition DimProduct = m
\t\tmode: import
\t\tsource =
""" + r"""				let
				    Source = Csv.Document(File.Contents(Text.TrimEnd(DataFolderPath, "\") & "\data\dim_products_reference.csv"), [Delimiter=",", Columns=4, Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
				    #"Promoted Headers" = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
				    #"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers", {{"ProductRaw", type text}, {"ProductShort", type text}, {"ProductGroup", type text}, {"SortOrder", Int64.Type}})
				in
				    #"Changed Type"

	annotation PBI_NavigationStepName = Navigation

	annotation PBI_ResultType = Table
"""
    with open(os.path.join(tables_dir, "DimProduct.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(dim_prod_tmdl)

    # 5. DimState.tmdl
    dim_state_tmdl = f"""table DimState
\tlineageTag: {det_uuid("tbl.DimState")}

\tcolumn StateCode
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.ds.StateCode")}
\t\tdataCategory: StateOrProvince
\t\tsummarizeBy: none
\t\tsourceColumn: StateCode

\t\tannotation SummarizationSetBy = Automatic

\tcolumn StateName
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.ds.StateName")}
\t\tdataCategory: StateOrProvince
\t\tsummarizeBy: none
\t\tsourceColumn: StateName

\t\tannotation SummarizationSetBy = Automatic

\tcolumn FullLocation
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.ds.FullLocation")}
\t\tdataCategory: StateOrProvince
\t\tsummarizeBy: none
\t\tsourceColumn: FullLocation

\t\tannotation SummarizationSetBy = Automatic

\tcolumn CensusRegion
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.ds.CensusRegion")}
\t\tsummarizeBy: none
\t\tsourceColumn: CensusRegion

\t\tannotation SummarizationSetBy = Automatic

\tcolumn CensusDivision
\t\tdataType: string
\t\tlineageTag: {det_uuid("col.ds.CensusDivision")}
\t\tsummarizeBy: none
\t\tsourceColumn: CensusDivision

\t\tannotation SummarizationSetBy = Automatic

\tcolumn Population2024
\t\tdataType: int64
\t\tformatString: #,0
\t\tlineageTag: {det_uuid("col.ds.Population2024")}
\t\tsummarizeBy: none
\t\tsourceColumn: Population2024

\t\tannotation SummarizationSetBy = User

\tpartition DimState = m
\t\tmode: import
\t\tsource =
""" + r"""				let
				    Source = Csv.Document(File.Contents(Text.TrimEnd(DataFolderPath, "\") & "\data\dim_us_states_reference.csv"), [Delimiter=",", Columns=6, Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
				    #"Promoted Headers" = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
				    #"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers", {{"StateCode", type text}, {"StateName", type text}, {"FullLocation", type text}, {"CensusRegion", type text}, {"CensusDivision", type text}, {"Population2024", Int64.Type}})
				in
				    #"Changed Type"

	annotation PBI_NavigationStepName = Navigation

	annotation PBI_ResultType = Table
"""
    with open(os.path.join(tables_dir, "DimState.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(dim_state_tmdl)

    # 6. _Measures.tmdl (30 clean formatted DAX measures in 5 Display Folders)
    measures_spec = [
        # (Name, Formula, Format, DisplayFolder)
        ("Total Complaints", "COUNTROWS ( FactComplaints )", "#,0", "01. Volume & Growth"),
        ("Complaints PY", "CALCULATE ( [Total Complaints], SAMEPERIODLASTYEAR ( DimDate[Date] ) )", "#,0", "01. Volume & Growth"),
        ("YoY Change %", "DIVIDE ( [Total Complaints] - [Complaints PY], [Complaints PY] )", "+0.0%;-0.0%;0.0%", "01. Volume & Growth"),
        ("Complaints YTD", "TOTALYTD ( [Total Complaints], DimDate[Date] )", "#,0", "01. Volume & Growth"),
        (
            "Complaints YTD PY",
            "VAR MaxDateInData = CALCULATE ( MAX ( DimDate[Date] ), ALLSELECTED ( FactComplaints ) )\n\t\t\tVAR MaxVisible = MIN ( MAX ( DimDate[Date] ), MaxDateInData )\n\t\t\tVAR StartOfPY = DATE ( YEAR ( MaxVisible ) - 1, 1, 1 )\n\t\t\tVAR EndOfPY = EDATE ( MaxVisible, -12 )\n\t\t\tRETURN\n\t\t\tCALCULATE ( [Total Complaints], DATESBETWEEN ( DimDate[Date], StartOfPY, EndOfPY ) )",
            "#,0",
            "01. Volume & Growth",
        ),
        ("YTD YoY Growth %", "DIVIDE ( [Complaints YTD] - [Complaints YTD PY], [Complaints YTD PY] )", "+0.0%;-0.0%;0.0%", "01. Volume & Growth"),
        ("Complaints PM", "CALCULATE ( [Total Complaints], DATEADD ( DimDate[Date], -1, MONTH ) )", "#,0", "01. Volume & Growth"),
        ("MoM Change %", "DIVIDE ( [Total Complaints] - [Complaints PM], [Complaints PM] )", "+0.0%;-0.0%;0.0%", "01. Volume & Growth"),
        ("% of Total Complaints", "DIVIDE ( [Total Complaints], CALCULATE ( [Total Complaints], ALLSELECTED ( FactComplaints ) ) )", "0.0%", "01. Volume & Growth"),
        ("Active Institutions", "DISTINCTCOUNT ( FactComplaints[Company] )", "0", "01. Volume & Growth"),
        ("Timely Responses", "SUM ( FactComplaints[IsTimelyFlag] )", "#,0", "02. SLA & Resolution"),
        ("Late Responses", "[Total Complaints] - [Timely Responses]", "#,0", "02. SLA & Resolution"),
        ("SLA Timely %", "DIVIDE ( [Timely Responses], [Total Complaints] )", "0.00%", "02. SLA & Resolution"),
        ("Monetary Relief Cases", "SUM ( FactComplaints[IsMonetaryReliefFlag] )", "#,0", "02. SLA & Resolution"),
        ("Monetary Relief %", "DIVIDE ( [Monetary Relief Cases], [Total Complaints] )", "0.0%", "02. SLA & Resolution"),
        ("Non-Monetary Relief Cases", "SUM ( FactComplaints[IsNonMonetaryReliefFlag] )", "#,0", "02. SLA & Resolution"),
        ("Non-Monetary Relief %", "DIVIDE ( [Non-Monetary Relief Cases], [Total Complaints] )", "0.0%", "02. SLA & Resolution"),
        ("Total Relief %", "DIVIDE ( [Monetary Relief Cases] + [Non-Monetary Relief Cases], [Total Complaints] )", "0.0%", "02. SLA & Resolution"),
        ("In Progress Backlog", "CALCULATE ( [Total Complaints], FactComplaints[Outcome] = \"In progress\" )", "#,0", "02. SLA & Resolution"),
        ("Avg Dispatch Lag (Days)", "AVERAGE ( FactComplaints[DispatchLagDays] )", "0.00", "02. SLA & Resolution"),
        ("Fraud Disputes", "SUM ( FactComplaints[IsFraudFlag] )", "#,0", "03. Fraud & Risk"),
        ("Fraud Dispute %", "DIVIDE ( [Fraud Disputes], [Total Complaints] )", "0.0%", "03. Fraud & Risk"),
        ("Vulnerable Consumer Cases", "SUM ( FactComplaints[IsVulnerableFlag] )", "#,0", "03. Fraud & Risk"),
        ("Vulnerable Share %", "DIVIDE ( [Vulnerable Consumer Cases], [Total Complaints] )", "0.0%", "03. Fraud & Risk"),
        ("FinTech Complaints", "CALCULATE ( [Total Complaints], DimCompany[InstitutionType] = \"FinTech & P2P\" )", "#,0", "03. Fraud & Risk"),
        ("Tier-1 Bank Complaints", "CALCULATE ( [Total Complaints], DimCompany[InstitutionType] = \"Tier-1 Bank\" )", "#,0", "03. Fraud & Risk"),
        (
            "Company Risk Rank",
            "IF ( HASONEVALUE ( DimCompany[CompanyName] ), RANKX ( ALLSELECTED ( DimCompany[CompanyName] ), [Total Complaints], , DESC, DENSE ) )",
            "0",
            "03. Fraud & Risk",
        ),
        ("States Covered", "CALCULATE ( DISTINCTCOUNT ( DimState[StateCode] ), DimState[StateCode] <> \"OTHER\" )", "0", "04. Geographic Risk"),
        (
            "US Population Covered",
            "CALCULATE ( SUM ( DimState[Population2024] ), DimState[Population2024] > 0 )",
            "#,0",
            "04. Geographic Risk",
        ),
        (
            "Complaints per 100k",
            "VAR Pop = [US Population Covered]\n\t\t\tRETURN\n\t\t\tIF ( Pop > 0, DIVIDE ( [Total Complaints], Pop / 100000 ) )",
            "0.0",
            "04. Geographic Risk",
        ),
        (
            "Complaints by Date Sent",
            "CALCULATE ( [Total Complaints], USERELATIONSHIP ( FactComplaints[DateSentKey], DimDate[DateKey] ) )",
            "#,0",
            "05. Inactive Date & Titles",
        ),
        (
            "Tooltip Company Header",
            "SELECTEDVALUE ( DimCompany[CompanyName], \"Institution Overview\" ) & \" · \" & SELECTEDVALUE ( DimCompany[InstitutionType], \"All Peers\" )",
            None,
            "05. Inactive Date & Titles",
        ),
        (
            "Tooltip State Header",
            "SELECTEDVALUE ( DimState[StateName], \"US Geographic Overview\" ) & \" (\" & SELECTEDVALUE ( DimState[CensusRegion], \"All Regions\" ) & \")\"",
            None,
            "05. Inactive Date & Titles",
        ),
        (
            "Drillthrough Header",
            "VAR Comp = SELECTEDVALUE ( DimCompany[CompanyName] )\n\t\t\tVAR Prod = SELECTEDVALUE ( DimProduct[ProductShort] )\n\t\t\tRETURN\n\t\t\t\"Deep-Dive: \" & COALESCE ( Comp, Prod, \"All Banking & FinTech Institutions\" )",
            None,
            "05. Inactive Date & Titles",
        ),
    ]

    m_lines = [f"table _Measures\n\tlineageTag: {det_uuid('tbl._Measures')}\n"]
    for mname, formula, fmt, folder in measures_spec:
        qname = f"'{mname}'" if (" " in mname or "%" in mname or "(" in mname or "-" in mname) else mname
        if "\n" in formula:
            m_lines.append(f"\tmeasure {qname} =\n\t\t\t{formula}")
        else:
            m_lines.append(f"\tmeasure {qname} = {formula}")
        if fmt:
            m_lines.append(f"\t\tformatString: {fmt}")
        m_lines.append(f"\t\tdisplayFolder: {folder}")
        m_lines.append(f"\t\tlineageTag: {det_uuid('meas.' + mname)}\n")

    m_lines.append(
        """\tpartition _Measures = m
\t\tmode: import
\t\tsource =
\t\t\t\tlet
\t\t\t\t    Source = Table.FromRows(Json.Document(Binary.Decompress(Binary.FromText("i44FAA==", BinaryEncoding.Base64), Compression.Deflate)), let _t = ((type nullable text) meta [Serialized.Text = true]) in type table [Column1 = _t]),
\t\t\t\t    #"Removed Columns" = Table.RemoveColumns(Source,{"Column1"})
\t\t\t\tin
\t\t\t\t    #"Removed Columns"

\tannotation PBI_ResultType = Table
"""
    )
    with open(os.path.join(tables_dir, "_Measures.tmdl"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(m_lines))

    # diagramLayout.json (Textbook Kimball Star Schema visual layout)
    diagram = {
        "version": "1.1.0",
        "diagrams": [
            {
                "ordinal": 0,
                "scrollPosition": {"x": 0, "y": 0},
                "nodes": [
                    {"location": {"x": 420, "y": 240}, "nodeIndex": "FactComplaints", "nodeLineageTag": det_uuid("tbl.FactComplaints"), "size": {"height": 340, "width": 250}, "zIndex": 1},
                    {"location": {"x": 60, "y": 240}, "nodeIndex": "DimDate", "nodeLineageTag": det_uuid("tbl.DimDate"), "size": {"height": 290, "width": 230}, "zIndex": 2},
                    {"location": {"x": 420, "y": 20}, "nodeIndex": "DimCompany", "nodeLineageTag": det_uuid("tbl.DimCompany"), "size": {"height": 170, "width": 250}, "zIndex": 3},
                    {"location": {"x": 790, "y": 240}, "nodeIndex": "DimProduct", "nodeLineageTag": det_uuid("tbl.DimProduct"), "size": {"height": 160, "width": 230}, "zIndex": 4},
                    {"location": {"x": 420, "y": 630}, "nodeIndex": "DimState", "nodeLineageTag": det_uuid("tbl.DimState"), "size": {"height": 210, "width": 250}, "zIndex": 5},
                    {"location": {"x": 1100, "y": 240}, "nodeIndex": "_Measures", "nodeLineageTag": det_uuid("tbl._Measures"), "size": {"height": 340, "width": 240}, "zIndex": 6},
                ],
                "name": "Star Schema",
                "zoomValue": 85,
                "pinKeyFieldsToTop": True,
                "showExtraHeaderInfo": True,
                "hideKeyFieldsWhenCollapsed": False,
                "tablesLocked": False,
            }
        ],
        "selectedDiagram": "Star Schema",
        "defaultDiagram": "Star Schema",
    }
    with open(os.path.join(mod_dir, "diagramLayout.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(diagram, f, indent=2)


# ==================== PBIR REPORT (9 PAGES) ====================

def write_page(pages_dir: str, page_id: str, display_name: str, visuals: list[dict], width: int = 1920, height: int = 1080, is_tooltip: bool = False, drillthrough_fields: list[tuple[str, str]] | None = None) -> None:
    pdir = os.path.join(pages_dir, page_id)
    vdir = os.path.join(pdir, "visuals")
    os.makedirs(vdir, exist_ok=True)

    page_obj = {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/2.1.0/schema.json",
        "name": page_id,
        "displayName": display_name,
        "displayOption": "ActualSize" if is_tooltip else "FitToPage",
        "height": height,
        "width": width,
        "objects": {
            "background": [
                {
                    "properties": {
                        "color": solid(C_CARD if is_tooltip else C_CANVAS),
                        "transparency": lit("0D"),
                    }
                }
            ]
        },
    }
    if is_tooltip:
        page_obj["visibility"] = "HiddenInViewMode"
        page_obj["type"] = "Tooltip"
    if drillthrough_fields:
        filters = []
        params = []
        for idx, (ent, prop) in enumerate(drillthrough_fields, 1):
            fname = f"dtf_{idx}"
            pname = f"dtp_{idx}"
            field_ref = {"Column": {"Expression": {"SourceRef": {"Entity": ent}}, "Property": prop}}
            filters.append({"name": fname, "field": field_ref, "type": "Categorical", "howCreated": "Drillthrough"})
            params.append({"name": pname, "boundFilter": fname, "fieldExpr": field_ref})
        page_obj["filterConfig"] = {"filters": filters}
        page_obj["pageBinding"] = {"name": f"dtpb_{page_id}", "type": "Drillthrough", "parameters": params}

    with open(os.path.join(pdir, "page.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(page_obj, f, indent=2, ensure_ascii=False)

    for v in visuals:
        vn = v["name"]
        one_vdir = os.path.join(vdir, vn)
        os.makedirs(one_vdir, exist_ok=True)
        with open(os.path.join(one_vdir, "visual.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(v, f, indent=2, ensure_ascii=False)


def build_report(rep_dir: str) -> None:
    def_dir = os.path.join(rep_dir, "definition")
    pages_dir = os.path.join(def_dir, "pages")
    base_theme_dir = os.path.join(rep_dir, "StaticResources", "SharedResources", "BaseThemes")
    reg_theme_dir = os.path.join(rep_dir, "StaticResources", "RegisteredResources")
    os.makedirs(pages_dir, exist_ok=True)
    os.makedirs(base_theme_dir, exist_ok=True)
    os.makedirs(reg_theme_dir, exist_ok=True)

    # definition.pbir
    with open(os.path.join(rep_dir, "definition.pbir"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"version": "4.0", "datasetReference": {"byPath": {"path": f"../{PROJECT_NAME}.SemanticModel"}}}, f, indent=2)

    # version.json
    with open(os.path.join(def_dir, "version.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/versionMetadata/1.0.0/schema.json",
                "version": "2.0.0",
            },
            f,
            indent=2,
        )

    # Copy base theme + write custom theme
    shutil.copy2(REF_BASE_THEME, os.path.join(base_theme_dir, "Fluent2-CY26SU11.json"))
    with open(os.path.join(reg_theme_dir, CUSTOM_THEME_FILE), "w", encoding="utf-8", newline="\n") as f:
        json.dump(CUSTOM_THEME, f, indent=2)

    # report.json
    rep_json = {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/report/3.4.0/schema.json",
        "themeCollection": {
            "baseTheme": {
                "name": "Fluent2-CY26SU11",
                "reportVersionAtImport": {"visual": "2.15.0", "report": "3.4.0", "page": "2.3.1"},
                "type": "SharedResources",
            },
            "customTheme": {
                "name": CUSTOM_THEME_FILE,
                "reportVersionAtImport": {"visual": "2.15.0", "report": "3.4.0", "page": "2.3.1"},
                "type": "RegisteredResources",
            },
        },
        "objects": {
            "section": [{"properties": {"verticalAlignment": lit("'Top'")}}],
            "outspacePane": [{"properties": {"expanded": lit("false")}}],
        },
        "resourcePackages": [
            {
                "name": "SharedResources",
                "type": "SharedResources",
                "items": [{"name": "Fluent2-CY26SU11", "path": "BaseThemes/Fluent2-CY26SU11.json", "type": "BaseTheme"}],
            },
            {
                "name": "RegisteredResources",
                "type": "RegisteredResources",
                "items": [{"name": CUSTOM_THEME_FILE, "path": CUSTOM_THEME_FILE, "type": "CustomTheme"}],
            },
        ],
        "settings": {
            "useStylableVisualContainerHeader": True,
            "exportDataMode": "AllowSummarized",
            "defaultDrillFilterOtherVisuals": True,
            "allowChangeFilterTypes": True,
            "useEnhancedTooltips": True,
            "useDefaultAggregateDisplayName": True,
        },
        "linguisticSchemaSyncVersion": 2,
    }
    with open(os.path.join(def_dir, "report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep_json, f, indent=2)

    # Page IDs
    P1 = "p0100000000000000001"  # Executive Overview
    P2 = "p0200000000000000002"  # US Geo Risk
    P3 = "p0300000000000000003"  # Bank & FinTech SLA
    P4 = "p0400000000000000004"  # Product & Fraud Risk
    P5 = "p0500000000000000005"  # Channels & Escalation
    P6 = "p0600000000000000006"  # Institution Deep-Dive (Drillthrough)
    P7 = "p0700000000000000007"  # Measure Check
    TT_COMP = "t0100000000000000001"
    TT_STATE = "t0200000000000000002"

    # pages.json
    with open(os.path.join(pages_dir, "pages.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.1.0/schema.json",
                "pageOrder": [P1, P2, P3, P4, P5, P6, P7, TT_COMP, TT_STATE],
                "activePageName": P1,
            },
            f,
            indent=2,
        )

    # --- PAGE 1: Executive Overview (Block 1: Dynamics & Spikes 2023-2026) ---
    p1_visuals = standard_sidebar("ov", "Executive Risk", "US Banking & FinTech") + [
        make_kpi_strip("ov06", ["Total Complaints", "YoY Change %", "Monetary Relief %", "SLA Timely %", "Fraud Dispute %"]),
        make_combo(
            "ov07",
            "DimDate",
            "YearMonth",
            "Total Complaints",
            "Fraud Dispute %",
            "Complaints Tripled in 2025 (177K, Jan Peak 62.4K) and Stayed Elevated in 2026 (145K)",
            286,
            152,
            1040,
            446,
            600,
        ),
        make_bar(
            "ov08",
            "DimCompany",
            "InstitutionType",
            "Total Complaints",
            "FinTech & P2P Drive 30.6% of Volume Despite Smaller Footprint Than Tier-1 Banks",
            1342,
            152,
            558,
            446,
            610,
            color=C_AMBER,
        ),
        make_bar(
            "ov09",
            "DimProduct",
            "ProductShort",
            "Total Complaints",
            "Credit Cards (36.9%) & Checking (34.1%) Lead Volume; P2P Accounts for 26.5%",
            286,
            614,
            800,
            446,
            620,
            color=C_PRIMARY,
        ),
        make_bar(
            "ov10",
            "DimCompany",
            "CompanyName",
            "Total Complaints",
            "Block (Cash App) Leads All 12 Institutions (66.1K), Ahead of JPMorgan Chase (60.2K)",
            1102,
            614,
            798,
            446,
            630,
            color=C_PRIMARY_DARK,
            tooltip_page=TT_COMP,
        ),
    ]
    write_page(pages_dir, P1, "Executive Overview", p1_visuals)

    # --- PAGE 2: US Geo Risk (Block 2: US State Choropleth + Per-100k Normalization) ---
    no_other = [exclude_value_filter("ex_other_st", "DimState", "StateCode", "OTHER")]
    p2_visuals = standard_sidebar("go", "US Geo Risk", "State Footprint & Per-100K") + [
        make_kpi_strip("go06", ["States Covered", "Total Complaints", "Complaints per 100k", "Monetary Relief %"]),
        make_filled_map(
            "go07",
            "DimState",
            "FullLocation",
            "DimState",
            "CensusRegion",
            ["Total Complaints", "Complaints per 100k", "Monetary Relief %", "Fraud Dispute %"],
            "US State Risk Map by Census Region (Hover Any State for Per-100K Risk & Product Mix)",
            286,
            152,
            860,
            908,
            600,
            tooltip_page=TT_STATE,
            filters=no_other,
        ),
        make_bar(
            "go08",
            "DimState",
            "StateName",
            "Complaints per 100k",
            "Population-Normalized Risk Leaders: DC (302.5), Nevada (205.9) & Georgia (197.2) per 100K",
            1162,
            152,
            738,
            446,
            610,
            color=C_ALERT,
            tooltip_page=TT_STATE,
            filters=no_other,
        ),
        make_bar(
            "go09",
            "DimState",
            "CensusRegion",
            "Total Complaints",
            "US South Generates Highest Complaint Volume, Led by Texas, Florida & Georgia",
            1162,
            614,
            738,
            446,
            620,
            color=C_PRIMARY,
            filters=no_other,
        ),
    ]
    write_page(pages_dir, P2, "US Geo Risk", p2_visuals)

    # --- PAGE 3: Bank & FinTech SLA (Block 3: Institution Benchmarking, SLA & Monetary Relief) ---
    p3_visuals = standard_sidebar("sl", "Bank & FinTech SLA", "Relief & Response Benchmark") + [
        make_kpi_strip("sl06", ["SLA Timely %", "Late Responses", "Monetary Relief Cases", "Monetary Relief %", "Avg Dispatch Lag (Days)"]),
        make_scatter(
            "sl07",
            "DimCompany",
            "CompanyName",
            "DimCompany",
            "InstitutionType",
            "Total Complaints",
            "Monetary Relief %",
            "Fraud Dispute %",
            "Risk Matrix: FinTechs Show 2.7x Higher Fraud Rate (24.0%) Yet 4x Lower Relief (4.1% vs. 16.6%)",
            286,
            152,
            1614,
            438,
            600,
            tooltip_page=TT_COMP,
        ),
        make_matrix(
            "sl08",
            [("DimCompany", "CompanyName"), ("DimCompany", "InstitutionType")],
            ["Total Complaints", "Monetary Relief %", "Non-Monetary Relief %", "SLA Timely %", "Fraud Dispute %", "Avg Dispatch Lag (Days)", "Company Risk Rank"],
            "Institution SLA & Relief Scorecard (Right-Click Any Bank or FinTech -> Drill Through to Deep-Dive)",
            286,
            606,
            1614,
            454,
            610,
            sort_meas="Total Complaints",
        ),
    ]
    write_page(pages_dir, P3, "Bank & FinTech SLA", p3_visuals)

    # --- PAGE 4: Product & Fraud Risk (Block 4: Product -> Issue Risk Structure) ---
    p4_visuals = standard_sidebar("pr", "Product & Fraud", "Product -> Issue Concentration") + [
        make_kpi_strip("pr06", ["Fraud Disputes", "Fraud Dispute %", "Total Complaints", "Monetary Relief %"]),
        make_treemap(
            "pr07",
            "DimProduct",
            "ProductShort",
            "FactComplaints",
            "Issue",
            "Total Complaints",
            "Product -> Issue Risk Map: Account Management, Statement Disputes & P2P Fraud",
            286,
            152,
            780,
            908,
            600,
        ),
        make_bar(
            "pr08",
            "FactComplaints",
            "Issue",
            "Total Complaints",
            "Top Consumer Issues: Managing an Account (19.8%), Transactions (12.5%) & Fraud (5.3%)",
            1082,
            152,
            818,
            446,
            610,
            color=C_PRIMARY,
        ),
        make_bar(
            "pr09",
            "DimProduct",
            "ProductShort",
            "Fraud Dispute %",
            "Nearly 1 in 3 Money Transfer & P2P Complaints (32.0%) Involve Fraud or Scams",
            1082,
            614,
            818,
            446,
            620,
            color=C_ALERT,
        ),
    ]
    write_page(pages_dir, P4, "Product & Fraud Risk", p4_visuals)

    # --- PAGE 5: Channels & Escalation (Block 5: Intake Channels & Monetary Relief Drivers) ---
    p5_visuals = standard_sidebar("ch", "Channels & Relief", "Escalation & Vulnerable Groups") + [
        make_kpi_strip("ch06", ["Total Complaints", "Vulnerable Consumer Cases", "Vulnerable Share %", "In Progress Backlog"]),
        make_bar(
            "ch07",
            "FactComplaints",
            "SubmittedVia",
            "Total Complaints",
            "Web Dominates Intake (91.8%, 424.6K) vs. Phone (3.8%) & Regulatory Referral (3.6%)",
            286,
            152,
            800,
            446,
            600,
            color=C_PRIMARY,
        ),
        make_bar(
            "ch08",
            "FactComplaints",
            "SubmittedVia",
            "Monetary Relief %",
            "Referral (17.5%) & Phone (14.4%) Channels Win Higher Monetary Relief Than Web (11.7%)",
            1102,
            152,
            798,
            446,
            610,
            color=C_AMBER,
        ),
        make_bar(
            "ch09",
            "FactComplaints",
            "Outcome",
            "Total Complaints",
            "77.1% Close With Explanation Only; 20.9% Achieve Monetary or Non-Monetary Relief",
            286,
            614,
            800,
            446,
            620,
            color=C_SLATE,
        ),
        make_matrix(
            "ch10",
            [("DimProduct", "ProductShort")],
            ["Total Complaints", "Monetary Relief %", "Non-Monetary Relief %", "Fraud Dispute %", "SLA Timely %", "Vulnerable Share %"],
            "Outcome & Escalation Scorecard by Product Line",
            1102,
            614,
            798,
            446,
            630,
            sort_meas="Total Complaints",
        ),
    ]
    write_page(pages_dir, P5, "Channels & Escalation", p5_visuals)

    # --- PAGE 6: Institution Deep-Dive (Drillthrough Page with Back Button) ---
    p6_visuals = [
        make_back_button("dd01", 20, 20, 110, 118),
        make_kpi_strip("dd02", ["Drillthrough Header"], x=146, y=20, w=620, h=118, z=200, val_size=16, lbl_size=9),
        make_kpi_strip("dd03", ["Total Complaints", "Monetary Relief %", "SLA Timely %", "Fraud Dispute %"], x=782, y=20, w=1118, h=118, z=300, val_size=22, lbl_size=10),
        make_line(
            "dd04",
            "DimDate",
            "YearMonth",
            ["Total Complaints", "Complaints PY"],
            "Selected Institution / Product Monthly Complaint Trajectory vs. Prior Year",
            20,
            154,
            1880,
            440,
            400,
        ),
        make_bar(
            "dd05",
            "FactComplaints",
            "Issue",
            "Total Complaints",
            "Top Consumer Issues for Selected Institution / Product",
            20,
            610,
            932,
            450,
            500,
            color=C_PRIMARY,
        ),
        make_bar(
            "dd06",
            "FactComplaints",
            "Outcome",
            "Total Complaints",
            "Resolution Outcomes for Selected Institution / Product",
            968,
            610,
            932,
            450,
            600,
            color=C_AMBER,
        ),
    ]
    write_page(
        pages_dir,
        P6,
        "Institution Deep-Dive",
        p6_visuals,
        drillthrough_fields=[("DimCompany", "CompanyName"), ("DimProduct", "ProductShort")],
    )

    # --- PAGE 7: Measure Check (DAX Verification & Inactive USERELATIONSHIP Audit) ---
    p7_visuals = [
        make_header_box(
            "mc01",
            "DAX Measure Verification & Time Intelligence Audit",
            "Includes Active DateReceived vs. Inactive DateSent (USERELATIONSHIP), YoY, YTD & SLA Metrics",
            "US Banking & FinTech Risk Monitor · Group 3 · DSSC 5109",
            x=20,
            y=20,
            w=1880,
            h=96,
        ),
        make_matrix(
            "mc02",
            [("DimDate", "Year"), ("DimDate", "MonthName")],
            [
                "Total Complaints",
                "Complaints PY",
                "YoY Change %",
                "Complaints YTD",
                "Complaints YTD PY",
                "Complaints by Date Sent",
                "SLA Timely %",
                "Monetary Relief %",
                "Fraud Dispute %",
                "Avg Dispatch Lag (Days)",
            ],
            None,
            20,
            132,
            1880,
            928,
            200,
        ),
    ]
    write_page(pages_dir, P7, "Measure Check", p7_visuals)

    # --- PAGE 8 (Hidden): TT_Company (440x300 Report-Page Tooltip) ---
    tt_comp_visuals = [
        make_kpi_strip("tc01", ["Tooltip Company Header"], x=10, y=8, w=420, h=46, z=100, val_size=12, lbl_size=8),
        make_kpi_strip("tc02", ["Total Complaints", "Monetary Relief %", "Fraud Dispute %"], x=10, y=60, w=420, h=82, z=200, val_size=15, lbl_size=8),
        make_line("tc03", "DimDate", "YearMonth", ["Total Complaints"], "Monthly Trend (2023–2026)", 10, 148, 420, 144, 300, show_legend=False),
    ]
    write_page(pages_dir, TT_COMP, "TT_Company", tt_comp_visuals, width=440, height=300, is_tooltip=True)

    # --- PAGE 9 (Hidden): TT_State (440x300 Report-Page Tooltip) ---
    tt_state_visuals = [
        make_kpi_strip("ts01", ["Tooltip State Header"], x=10, y=8, w=420, h=46, z=100, val_size=12, lbl_size=8),
        make_kpi_strip("ts02", ["Total Complaints", "Complaints per 100k", "Monetary Relief %"], x=10, y=60, w=420, h=82, z=200, val_size=15, lbl_size=8),
        make_bar("ts03", "DimProduct", "ProductShort", "Total Complaints", "Product Mix", 10, 148, 420, 144, 300, color=C_PRIMARY),
    ]
    write_page(pages_dir, TT_STATE, "TT_State", tt_state_visuals, width=440, height=300, is_tooltip=True)


def build_project_at(target_dir: str, include_data: bool) -> None:
    os.makedirs(target_dir, exist_ok=True)
    rep_dir = os.path.join(target_dir, f"{PROJECT_NAME}.Report")
    mod_dir = os.path.join(target_dir, f"{PROJECT_NAME}.SemanticModel")
    for d in (rep_dir, mod_dir):
        if os.path.exists(d):
            shutil.rmtree(d)

    pbip = {
        "version": "1.0",
        "artifacts": [{"report": {"path": f"{PROJECT_NAME}.Report"}}],
        "settings": {"enableAutoRecovery": True},
    }
    with open(os.path.join(target_dir, f"{PROJECT_NAME}.pbip"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(pbip, f, indent=2)

    build_semantic_model(mod_dir)
    build_report(rep_dir)

    if include_data:
        dst_data = os.path.join(target_dir, "data")
        os.makedirs(dst_data, exist_ok=True)
        for fn in [
            "cfpb_raw_complaints_2023_2026.csv",
            "dim_companies_reference.csv",
            "dim_products_reference.csv",
            "dim_us_states_reference.csv",
        ]:
            shutil.copy2(os.path.join(DATA_DIR, fn), os.path.join(dst_data, fn))

        readme = f"""US BANKING & FINTECH RISK MONITOR (2023-2026) — WINDOWS POWER BI SETUP
======================================================================

1. Extract this folder to a short Windows path, ideally:
   {DEFAULT_WIN_FOLDER}
   (So inside {DEFAULT_WIN_FOLDER} you see:
    - {PROJECT_NAME}.pbip
    - {PROJECT_NAME}.Report/
    - {PROJECT_NAME}.SemanticModel/
    - data/cfpb_raw_complaints_2023_2026.csv + 3 reference CSVs)

2. Double-click `{PROJECT_NAME}.pbip` to open in Windows Power BI Desktop.

3. If you placed the folder in a DIFFERENT path (e.g. C:\\Users\\YourName\\Desktop\\US_Banking_FinTech_Risk_Monitor_BI):
   - Home -> Transform data -> Edit parameters
   - Update `DataFolderPath` to your exact folder path (with or without trailing backslash)
   - Click OK -> Apply changes

4. Click Home -> Refresh (loads all 462,295 official CFPB complaints in ~5-8 seconds).

5. Save as single-file backup for submission / Power BI Web upload:
   - File -> Save As -> `.pbix` -> `US_Banking_FinTech_Risk_Monitor_Group3.pbix`
   - Optional: Home -> Publish to Power BI Service.

6. Note on Filled Map (Page 2: US Geo Risk):
   - Ensure Power BI Desktop has "Map and Filled Map visuals" enabled in:
     File -> Options -> Global -> Security -> Use Map and Filled Map visuals (checked).
"""
        with open(os.path.join(target_dir, "README_HOW_TO_OPEN.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(readme)


def main() -> None:
    build_project_at(BASE_DIR, include_data=False)
    build_project_at(DL_OUT, include_data=True)
    print("Built repo PBIP at:", BASE_DIR)
    print("Built standalone Windows package at:", DL_OUT)


if __name__ == "__main__":
    main()
