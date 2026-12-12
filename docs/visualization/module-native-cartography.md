# Module-native scientific visualization

The module-native registry adds 76 evidence-bound products for all 52 registered research tools. It is separate from 82 sealed legacy defaults and 500 field/operator recipes. A recipe is a scientific product, not a palette variant. Native and supplemental figures are selectable through the existing figure API and included in all-profile collection export; existing sealed all_steps report defaults remain unchanged.

New grammars include exact cell-edge thematic zones, directed drainage, native support masks, paired routing and terminal maps, signed classifications, log intensity, LiDAR sample hexbins and section plates, joint estimate/uncertainty density, exceedance and hypsometric curves, alluvial flows, normalized confusion matrices, and module-specific diagnostics. Not every tool has spatial evidence: numerical-only tools retain explicit diagnostics rather than fabricated maps.

```powershell
python -m pytest -q tests/visualization/test_research_native_figures.py
python -m tooling.qualify_research_figures --native --output build/native-figure-qualification.json
python -m tooling.research_atlas_export --input build/xiamen-study/research.zip --output build/xiamen-native-atlas --profile all
```

The all-profile export reports unique native recipe coverage by source tool, including missing source inputs. A prior immutable collection may omit new native evidence, notably conditioning and Moran permutation data; rerun the corresponding source tool. The separate actual-kernel qualification fails on missing recipes. No claim of independent geographic accuracy or exhaustive coverage of every non-research application endpoint is made.

Native raster producers now retain exact categorical mosaics, paired comparison masks, OLS and Sen slope fields, local cluster codes, adjusted temporal q-values and harmonic break flags. These are actual approved numerical result fields, not reconstructed from aggregate counts. Quantile class legends show numerical bounds; older collections may require new runs to obtain these fields.
