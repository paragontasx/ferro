//! A kernel's whole Metal source for one instantiation (following MLX's `metal_kernel.cpp`, MIT):
//! preamble, header, `template <…>`, the signature from the inputs, outputs and attributes the body
//! mentions, the body, and an explicit instantiation named with `host_name`.
//!
//! Pure text: no device, no unsafe.

use std::fmt::Write as _;

use crate::backend::{Instance, KernelDef, TemplateValue};
use crate::elem::Elem;
use crate::error::GpuError;

/// What every kernel may name before its header (R6). MLX's bf16 math overloads are left out: no ported body needs
/// them (PLAN §4.3).
pub const PREAMBLE: &str = "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\ntypedef half float16_t;\n";

/// The attributes a body may name, with their types, in canonical MSL order.
pub const METAL_ATTRIBUTES: [(&str, &str); 20] = [
    ("dispatch_quadgroups_per_threadgroup", "uint"),
    ("dispatch_simdgroups_per_threadgroup", "uint"),
    ("dispatch_threads_per_threadgroup", "uint3"),
    ("grid_origin", "uint3"),
    ("grid_size", "uint3"),
    ("quadgroup_index_in_threadgroup", "uint"),
    ("quadgroups_per_threadgroup", "uint"),
    ("simdgroup_index_in_threadgroup", "uint"),
    ("simdgroups_per_threadgroup", "uint"),
    ("thread_execution_width", "uint"),
    ("thread_index_in_quadgroup", "uint"),
    ("thread_index_in_simdgroup", "uint"),
    ("thread_index_in_threadgroup", "uint"),
    ("thread_position_in_grid", "uint3"),
    ("thread_position_in_threadgroup", "uint3"),
    ("threadgroup_position_in_grid", "uint3"),
    ("threadgroups_per_grid", "uint3"),
    ("threads_per_grid", "uint3"),
    ("threads_per_simdgroup", "uint"),
    ("threads_per_threadgroup", "uint3"),
];

/// One rendered instantiation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rendered {
    /// The kernel function's (host) name.
    pub function: String,
    /// The whole source handed to the compiler.
    pub source: String,
    /// Per input: whether the body names `<input>_shape` (a device input then binds its shape after it).
    pub shape_inputs: Vec<bool>,
}

fn template_value(v: TemplateValue) -> String {
    match v {
        TemplateValue::Int(i) => i.to_string(),
        TemplateValue::Bool(b) => if b { "true" } else { "false" }.to_string(),
        TemplateValue::Type(e) => e.msl().to_string(),
    }
}

/// The function name: the kernel's name, the template values, then each input's and output's type,
/// made a valid identifier.
pub fn function_name(def: &KernelDef, inst: &Instance<'_>) -> String {
    let mut n = String::from(def.name);
    if !inst.templates.is_empty() {
        // Join the name and template values with two underscores, and values with one.
        n.push('_');
        for (_, v) in inst.templates {
            n.push('_');
            match v {
                TemplateValue::Int(i) if *i < 0 => write!(n, "m{}", -(*i as i64)).unwrap(),
                TemplateValue::Int(i) => write!(n, "{i}").unwrap(),
                TemplateValue::Bool(b) => n.push(if *b { '1' } else { '0' }),
                TemplateValue::Type(e) => n.push_str(e.msl()),
            }
        }
    }
    for (e, scalar) in inst.inputs {
        n.push('_');
        n.push_str(e.msl());
        if *scalar {
            n.push('s');
        }
    }
    for e in inst.outputs {
        n.push('_');
        n.push_str(e.msl());
    }
    n
}

/// The whole source of `def` at `inst`. Refuses a body that names `<input>_strides` or `<input>_ndim` (no ported
/// kernel uses them) and arity that does not match the definition.
pub fn render(def: &KernelDef, inst: &Instance<'_>) -> Result<Rendered, GpuError> {
    if inst.inputs.len() != def.inputs.len() || inst.outputs.len() != def.outputs.len() {
        return Err(GpuError::BadLaunch(format!(
            "kernel `{}` has {} inputs and {} outputs; the instance gives {} and {}",
            def.name,
            def.inputs.len(),
            def.outputs.len(),
            inst.inputs.len(),
            inst.outputs.len()
        )));
    }
    let mut shape_inputs = Vec::with_capacity(def.inputs.len());
    for name in &def.inputs {
        for suffix in ["_strides", "_ndim"] {
            if def.body.contains(&format!("{name}{suffix}")) {
                return Err(GpuError::BadLaunch(format!(
                    "kernel `{}` names `{name}{suffix}`: only `_shape` is supported",
                    def.name
                )));
            }
        }
        shape_inputs.push(def.body.contains(&format!("{name}_shape")));
    }
    let function = function_name(def, inst);
    let mut s = String::with_capacity(PREAMBLE.len() + def.header.len() + def.body.len() + 1024);
    s.push_str(PREAMBLE);
    s.push_str(&def.header);
    if !inst.templates.is_empty() {
        s.push_str("template <");
        for (i, (name, v)) in inst.templates.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(match v {
                TemplateValue::Int(_) => "int",
                TemplateValue::Bool(_) => "bool",
                TemplateValue::Type(_) => "typename",
            });
            s.push(' ');
            s.push_str(name);
        }
        s.push_str(">\n");
    }
    writeln!(s, "[[kernel]] void {function}(").unwrap();
    let mut index = 0usize;
    for (i, name) in def.inputs.iter().enumerate() {
        let (elem, scalar): (Elem, bool) = inst.inputs[i];
        writeln!(
            s,
            "  const {} {}{} {} [[buffer({index})]],",
            if scalar { "constant" } else { "device" },
            elem.msl(),
            if scalar { "&" } else { "*" },
            name
        )
        .unwrap();
        index += 1;
        if scalar {
            continue;
        }
        if shape_inputs[i] {
            writeln!(s, "  const constant int* {name}_shape [[buffer({index})]],").unwrap();
            index += 1;
        }
    }
    let attrs: Vec<&(&str, &str)> = METAL_ATTRIBUTES
        .iter()
        .filter(|(a, _)| def.body.contains(a))
        .collect();
    for (i, name) in def.outputs.iter().enumerate() {
        let last = i + 1 == def.outputs.len() && attrs.is_empty();
        write!(
            s,
            "  device {}* {} [[buffer({index})]]",
            inst.outputs[i].msl(),
            name
        )
        .unwrap();
        s.push_str(if last { ") {\n" } else { ",\n" });
        index += 1;
    }
    for (i, (a, ty)) in attrs.iter().enumerate() {
        write!(s, "  {ty} {a} [[{a}]]").unwrap();
        s.push_str(if i + 1 == attrs.len() { ") {\n" } else { ",\n" });
    }
    s.push_str(&def.body);
    s.push_str("\n}\n");
    if !inst.templates.is_empty() {
        let vals: Vec<String> = inst
            .templates
            .iter()
            .map(|(_, v)| template_value(*v))
            .collect();
        let vals = vals.join(", ");
        writeln!(
            s,
            "\ntemplate [[host_name(\"{function}\")]] [[kernel]] decltype({function}<{vals}>) {function}<{vals}>;"
        )
        .unwrap();
    }
    Ok(Rendered {
        function,
        source: s,
        shape_inputs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Lang;

    /// Rendered layout for an int template, a type template, a scalar input, a `_shape` input and
    /// two outputs.
    #[test]
    fn render_produces_expected_layout() {
        let def = KernelDef {
            name: "k",
            lang: Lang::Msl,
            header: "// header\n".into(),
            body: "uint i = thread_position_in_grid.x;\nif (i < uint(x_shape[0])) { y[i] = T(x[i] * float(A) + s); z[i] = x[i]; }".into(),
            inputs: vec!["x", "s"],
            outputs: vec!["y", "z"],
        };
        let inst = Instance {
            templates: &[
                ("A", TemplateValue::Int(3)),
                ("T", TemplateValue::Type(Elem::BF16)),
            ],
            inputs: &[(Elem::F32, false), (Elem::F32, true)],
            outputs: &[Elem::BF16, Elem::F32],
        };
        let r = render(&def, &inst).unwrap();
        let want = format!(
            "{PREAMBLE}// header\ntemplate <int A, typename T>\n[[kernel]] void k__3_bfloat16_t_float_floats_bfloat16_t_float(\n  const device float* x [[buffer(0)]],\n  const constant int* x_shape [[buffer(1)]],\n  const constant float& s [[buffer(2)]],\n  device bfloat16_t* y [[buffer(3)]],\n  device float* z [[buffer(4)]],\n  uint3 thread_position_in_grid [[thread_position_in_grid]]) {{\n{}\n}}\n\ntemplate [[host_name(\"k__3_bfloat16_t_float_floats_bfloat16_t_float\")]] [[kernel]] decltype(k__3_bfloat16_t_float_floats_bfloat16_t_float<3, bfloat16_t>) k__3_bfloat16_t_float_floats_bfloat16_t_float<3, bfloat16_t>;\n",
            def.body
        );
        assert_eq!(r.source, want);
        assert_eq!(r.shape_inputs, vec![true, false]);
    }

    #[test]
    fn strides_and_ndim_are_refused() {
        for body in ["y[0] = x_strides[0];", "y[0] = x_ndim;"] {
            let def = KernelDef {
                name: "k",
                lang: Lang::Msl,
                header: String::new(),
                body: body.into(),
                inputs: vec!["x"],
                outputs: vec!["y"],
            };
            let inst = Instance {
                templates: &[],
                inputs: &[(Elem::F32, false)],
                outputs: &[Elem::F32],
            };
            assert!(matches!(render(&def, &inst), Err(GpuError::BadLaunch(_))));
        }
    }

    #[test]
    fn no_attributes_closes_on_the_last_output() {
        let def = KernelDef {
            name: "k",
            lang: Lang::Msl,
            header: String::new(),
            body: "y[0] = x[0];".into(),
            inputs: vec!["x"],
            outputs: vec!["y"],
        };
        let inst = Instance {
            templates: &[],
            inputs: &[(Elem::U32, false)],
            outputs: &[Elem::U32],
        };
        let r = render(&def, &inst).unwrap();
        assert!(
            r.source
                .contains("  device uint32_t* y [[buffer(1)]]) {\ny[0] = x[0];\n}\n")
        );
        assert!(!r.source.contains("template"));
    }
}
