# Nominal mechanical reconstruction inputs

The archive covers 22 MDCK islands and 570 bead-displacement frames. It packages numerical data from the published island recordings by Aashrith Saraswathibhatla, Emmett E. Galles and Jacob Notbohm. The five deposits are available under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). [Versioned source collection](https://doi.org/10.6084/m9.figshare.c.4945206.v2) · [Data descriptor](https://doi.org/10.1038/s41597-020-0540-5)

| Archive group | Islands | Original Figshare version | Figshare archive MD5 |
|---|---:|---|---|
| Low cell density | 4 | [Low density islands, v1](https://doi.org/10.6084/m9.figshare.12158757.v1) | `d28890e14441de9e32c289e10cb1eb96` |
| High cell density | 4 | [High density islands, v1](https://doi.org/10.6084/m9.figshare.12158784.v1) | `5145b483ca84595ddb8d5b3b73e58c5b` |
| Cytochalasin D and vehicle controls | 6 | [Cytochalasin D islands, v2](https://doi.org/10.6084/m9.figshare.12158970.v2) | `6ba94ba1bcd8e17891180995e353946e` |
| CN03 vehicle controls | 4 | [CN03 islands 1–4, v1](https://doi.org/10.6084/m9.figshare.12159441.v1) | `ba571c4dec98dadf74e089b0d2089dc5` |
| CN03 treatment | 4 | [CN03 islands 5–8, v1](https://doi.org/10.6084/m9.figshare.12159024.v1) | `09119f0bc527f9308923206234701937` |

The input manifest identifies each recording and lists SHA-256 digests of the original members and their numerical conversions. Each original member was checked against the archive directory CRC and its acquisition receipt. The MD5 values above identify the full Figshare archives. Preparation used byte-range acquisition to retrieve the selected members. Original coordinates, displacement values, array dimensions and frame ordering were preserved. The conversion stores the following components.

| File per recording | Contents |
|---|---|
| `beads.npz` | `x,y,u,v,d0,inc,w0` from `tract_results.mat`. The displacement fields are the deposited, postprocessed digital image correlation inputs to traction inversion. |
| `cells.npz` | `x,y,u,v` from `cell_displacements.mat`. |
| `domain.npz` | `domain`, the binary foreground membership of `domain.tif`, produced by thresholding at `> 0`. |
| `mesh.npz` | `triangles` and `triangle_offsets`, storing the ordered finite-element connectivity of each frame. Indices were converted from one-based to zero-based. |
| `interpolation.npz` | `interpolation`, three zero-based indices per bead-grid point selecting the stress interpolation triangle. All three are −1 outside the support. These indices refer to the centroids of the retained finite elements. |

The cell and bead grids are in one-based image pixels, with displacement arrays in row × column × time order. The original pixel size is 0.66 µm and the acquisition interval within a recording phase is 10 minutes. For the perturbation datasets, the bead series includes the six pretreatment frames and the analysed cell intervals come from the post-treatment series. Image masks use time × row × column order.

For the finite-element reconstruction, the binary mask is sampled on the bead grid and dilated by a six-grid-cell disk. Coordinates from that mask in column-major order matched the point coordinates used in the original Figure 4B analysis exactly in all 570 frames. The connectivity and interpolation are derived additions to the data deposit. They preserve the Figure 4B triangulation and its selection among geometrically admissible triangles. The reference geometry uses Octave 10.3.0. Its `delaunay` function triangulates the bead-grid nodes. This mesh retains triangles whose signed area is at least 10⁻⁶ times the median signed area. The same function triangulates the retained element centroids and `tsearch` locates each bead-grid point in that centroid triangulation. [Original traction and stress methods](https://github.com/jknotbohm/Cell-Traction-Stress)

The resolved numerical arrays are the input to the nominal analysis only. The archive excludes microscopy images of cells and fluorescent beads, traction and stress values, model features, predictions and fitted parameters. The workflow retains the original stress-free reference convention embodied in the bead displacement fields. Image correlation and segmentation are outside this reproduction boundary. The reconstructed stress depends on the specified monolayer parameters and boundary condition.
