# Ultimate Cheat Sheet: Vector Spaces, R⁴, and Quaternions

## 1. Vector Space
- **Definition:** Set of vectors closed under addition & scalar multiplication.
- **Properties:** Linear combinations of vectors stay in the space.
- **Examples:** Rⁿ, polynomial spaces, function spaces.

---

## 2. R⁴
- **Definition:** 4D real vectors `(x1, x2, x3, x4)`
- **Operations:**
  - **Addition:** `(x1,x2,x3,x4) + (y1,y2,y3,y4) = (x1+y1, x2+y2, x3+y3, x4+y4)`
  - **Scalar multiplication:** `a * (x1,x2,x3,x4) = (a*x1, a*x2, a*x3, a*x4)`
- **Visualization:**

---

## 3. Quaternions (H)
- **Definition:** `a + b*i + c*j + d*k`, `a,b,c,d ∈ R`
- **Basis:** `{1, i, j, k}`
- **Operations:**
  - Addition & scalar multiplication: component-wise
  - Multiplication: `i^2 = j^2 = k^2 = i*j*k = -1` (non-commutative)
- **Interpretation:** 4D vector space + division algebra, used for 3D rotations

---

## 4. Comparison Table

| Concept | Definition | Key Notes |
|---------|------------|-----------|
| Vector Space | Set of vectors closed under addition & scalar multiplication | Linear combinations stay in space |
| R⁴ | 4D real vectors `(x1,x2,x3,x4)` | Component-wise addition & scalar multiplication |
| Quaternions H | `a + b*i + c*j + d*k` | 4D vector space + multiplication `i^2=j^2=k^2=i*j*k=-1`, division algebra |

---

## 5. One-Line Quick Notes
- **Vector Space:** vectors + addition & scalar multiplication
- **R⁴:** 4D real vectors `(x1,x2,x3,x4)`
- **Quaternions:** 4D vectors + non-commutative multiplication, used for 3D rotations
