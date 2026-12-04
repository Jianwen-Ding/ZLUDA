//! `sin.approx.f32` and `cos.approx.f32` of one operand in one basic block (rotary embeddings, twiddle
//! factors, polar to Cartesian) as one `fsincos2_f32` helper call: the correctly rounded helpers' fast path
//! (ptx/lib/metal_impl/float.inc) then reduces the operand and evaluates its polynomials once for both.
//!
//! The pair's helper calls (`fsincos_f32`, its control word's bit 0 selecting cos) are merged at the first
//! one when nothing between them is a label or a branch, writes the operand or the second destination, or
//! reads the second destination, and the first destination is neither the operand nor the second one; the
//! control words agree but for bit 0 (.ftz).
use super::*;
use ptx_parser as ast;

/// How far after a sin / cos call its partner is looked for (statements).
const WINDOW: usize = 96;

pub(crate) fn run<'input>(
    directives: Vec<Directive2<ast::Instruction<SpirvWord>, SpirvWord>>,
) -> Result<Vec<Directive2<ast::Instruction<SpirvWord>, SpirvWord>>, TranslateError> {
    Ok(directives
        .into_iter()
        .map(|directive| match directive {
            Directive2::Method(mut method) => {
                if let Some(body) = method.body.take() {
                    method.body = Some(run_body(body));
                }
                Directive2::Method(method)
            }
            d => d,
        })
        .collect())
}

type S = Statement<ast::Instruction<SpirvWord>, SpirvWord>;

/// (dst, src, control word) of a `fsincos_f32` call
fn sincos(s: &S) -> Option<(SpirvWord, SpirvWord, SpirvWord)> {
    match s {
        Statement::Instruction(ast::Instruction::Helper { data, arguments })
            if data.name == "fsincos_f32" && arguments.dst2.is_none() =>
        {
            Some((arguments.dst?, arguments.src1?, arguments.src2?))
        }
        _ => None,
    }
}

/// The identifiers a statement reads and writes, or None for a label, control flow (a block's end) or a
/// statement this pass does not look into.
fn operands(s: &S) -> Option<(Vec<SpirvWord>, Vec<SpirvWord>)> {
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    match s {
        Statement::Instruction(i) => {
            if matches!(i, ast::Instruction::Bra { .. } | ast::Instruction::Ret { .. }) {
                return None;
            }
            ast::visit(i, &mut |arg: &SpirvWord, _: Option<(&ast::Type, ast::StateSpace)>, is_dst: bool, _: bool| {
                if is_dst {
                    writes.push(*arg);
                } else {
                    reads.push(*arg);
                }
                Ok::<_, ()>(())
            })
            .ok()?;
        }
        Statement::Constant(c) => writes.push(c.dst),
        _ => return None,
    }
    Some((reads, writes))
}

fn run_body(mut body: Vec<S>) -> Vec<S> {
    // the control words' values
    let consts: FxHashMap<SpirvWord, u64> = body
        .iter()
        .filter_map(|s| match s {
            Statement::Constant(ConstantDefinition { dst, value: ast::ImmediateValue::U64(v), .. }) => {
                Some((*dst, *v))
            }
            Statement::Constant(ConstantDefinition { dst, value: ast::ImmediateValue::S64(v), .. }) => {
                Some((*dst, *v as u64))
            }
            _ => None,
        })
        .collect();
    let mut removed = vec![false; body.len()];
    for i in 0..body.len() {
        if removed[i] {
            continue;
        }
        let Some((d1, x, c1)) = sincos(&body[i]) else { continue };
        let Some(&k1) = consts.get(&c1) else { continue };
        if d1 == x {
            continue;
        }
        let mut found = None;
        for j in i + 1..body.len().min(i + 1 + WINDOW) {
            if removed[j] {
                continue;
            }
            if let Some((d2, x2, c2)) = sincos(&body[j]) {
                if x2 == x && d2 != d1 {
                    if let Some(&k2) = consts.get(&c2) {
                        if k1 ^ k2 == 1 {
                            found = Some((j, d2));
                            break;
                        }
                    }
                }
            }
            match operands(&body[j]) {
                Some((_, writes)) if !writes.contains(&x) => {}
                _ => break,
            }
        }
        let Some((j, d2)) = found else { continue };
        // nothing between reads or writes the partner's destination
        let clash = (i + 1..j).any(|m| {
            !removed[m]
                && operands(&body[m]).map_or(true, |(r, w)| r.contains(&d2) || w.contains(&d2))
        });
        if clash {
            continue;
        }
        // (the helper takes .ftz from the control word, either call's)
        let (sin_dst, cos_dst) = if k1 & 1 == 0 { (d1, d2) } else { (d2, d1) };
        let Statement::Instruction(ast::Instruction::Helper { mut data, mut arguments }) =
            std::mem::replace(&mut body[i], Statement::Label(SpirvWord(0)))
        else {
            unreachable!()
        };
        data.name = "fsincos2_f32".to_string();
        data = data.with(1, ast::ScalarType::B32);
        arguments.dst = Some(sin_dst);
        arguments.dst2 = Some(cos_dst);
                body[i] = Statement::Instruction(ast::Instruction::Helper { data, arguments });
        removed[j] = true;
    }
    body.into_iter()
        .zip(removed)
        .filter_map(|(s, r)| (!r).then_some(s))
        .collect()
}
