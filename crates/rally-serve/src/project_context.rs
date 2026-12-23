use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use quote::ToTokens;
use syn::{ImplItem, Item, TraitItem, Visibility};

pub const DEFAULT_MAX_CONTEXT_CHARS: usize = 1_200;

pub struct ProjectContextCollector {
    search_roots: Vec<PathBuf>,
    max_context_chars: usize,
    file_cache: HashMap<PathBuf, (Option<SystemTime>, Vec<ExtractedDecl>)>,
}

#[derive(Debug, Clone)]
struct ExtractedDecl {
    name: String,
    signature: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedImport {
    segments: Vec<String>,
    symbols: Vec<String>,
}

impl ProjectContextCollector {
    pub fn new(workspace_root: impl Into<PathBuf>, max_context_chars: usize) -> Self {
        let workspace_root = workspace_root.into();
        let mut search_roots = vec![workspace_root.join("src")];
        let crates_dir = workspace_root.join("crates");
        if let Ok(entries) = std::fs::read_dir(&crates_dir) {
            for entry in entries.flatten() {
                let src = entry.path().join("src");
                if src.is_dir() {
                    search_roots.push(src);
                }
            }
        }

        Self {
            search_roots,
            max_context_chars,
            file_cache: HashMap::new(),
        }
    }

    pub fn collect_for_prefix(&mut self, prefix: &str) -> String {
        let imports = extract_crate_imports(prefix);
        if imports.is_empty() {
            return String::new();
        }

        let mut seen_files = HashSet::new();
        let mut snippets = Vec::new();
        let mut used_chars = 0usize;

        for imp in imports {
            let Some(path) = self.resolve_module_path(&imp.segments) else {
                continue;
            };
            if !seen_files.insert(path.clone()) {
                continue;
            }

            let decls = self.load_or_parse_decls(&path);
            if decls.is_empty() {
                continue;
            }

            let mut ordered: Vec<&ExtractedDecl> = Vec::new();
            if !imp.symbols.is_empty() {
                for decl in &decls {
                    if imp.symbols.iter().any(|s| s == &decl.name) {
                        ordered.push(decl);
                    }
                }
            }
            if ordered.is_empty() {
                ordered.extend(decls.iter());
            }

            for decl in ordered {
                let entry_len = decl.signature.len() + 1;
                if used_chars + entry_len > self.max_context_chars {
                    break;
                }
                snippets.push(decl.signature.clone());
                used_chars += entry_len;
            }

            if used_chars >= self.max_context_chars {
                break;
            }
        }

        if snippets.is_empty() {
            return String::new();
        }

        snippets.join("\n")
    }

    fn resolve_module_path(&self, segments: &[String]) -> Option<PathBuf> {
        if segments.is_empty() {
            return None;
        }

        for len in (1..=segments.len()).rev() {
            let rel_segments = &segments[..len];
            for root in &self.search_roots {
                let mut file_path = root.clone();
                for seg in &rel_segments[..rel_segments.len() - 1] {
                    file_path.push(seg);
                }
                let last = &rel_segments[rel_segments.len() - 1];

                let direct = file_path.join(format!("{last}.rs"));
                if direct.is_file() {
                    return Some(direct);
                }
                let mod_rs = file_path.join(last).join("mod.rs");
                if mod_rs.is_file() {
                    return Some(mod_rs);
                }
            }
        }

        None
    }

    fn load_or_parse_decls(&mut self, path: &Path) -> Vec<ExtractedDecl> {
        let mtime = std::fs::metadata(path).ok().and_then(|m| m.modified().ok());
        if let Some((cached_mtime, cached_decls)) = self.file_cache.get(path)
            && *cached_mtime == mtime
        {
            return cached_decls.clone();
        }

        let Ok(source) = std::fs::read_to_string(path) else {
            return Vec::new();
        };
        let decls = extract_rust_signatures(&source);
        self.file_cache
            .insert(path.to_path_buf(), (mtime, decls.clone()));
        decls
    }
}

fn extract_crate_imports(prefix: &str) -> Vec<ParsedImport> {
    let mut results = Vec::new();

    for raw_line in prefix.lines() {
        let line = raw_line.trim();
        let Some(rest) = line.strip_prefix("use ") else {
            continue;
        };
        let Some(rest) = rest.strip_prefix("crate::") else {
            continue;
        };
        let body = rest.trim_end_matches(';').trim();
        if body.is_empty() {
            continue;
        }

        if let Some(brace_start) = body.find('{') {
            let path_part = body[..brace_start].trim_end_matches("::").trim();
            let brace_end = body.rfind('}').unwrap_or(body.len());
            let inner = &body[brace_start + 1..brace_end];

            let segments: Vec<String> = path_part
                .split("::")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();
            let symbols: Vec<String> = inner
                .split(',')
                .map(|s| s.split(" as ").next().unwrap_or(s).trim())
                .filter(|s| !s.is_empty() && *s != "self" && *s != "*")
                .map(ToString::to_string)
                .collect();

            if !segments.is_empty() {
                results.push(ParsedImport { segments, symbols });
            }
        } else {
            let clean = body.split(" as ").next().unwrap_or(body).trim();
            let segments: Vec<String> = clean
                .split("::")
                .map(str::trim)
                .filter(|s| !s.is_empty() && *s != "*")
                .map(ToString::to_string)
                .collect();
            if !segments.is_empty() {
                let symbols = segments.last().cloned().into_iter().collect();
                results.push(ParsedImport { segments, symbols });
            }
        }
    }

    results
}

fn extract_rust_signatures(source: &str) -> Vec<ExtractedDecl> {
    let Ok(file) = syn::parse_file(source) else {
        return Vec::new();
    };

    let mut decls = Vec::new();
    for item in file.items {
        match item {
            Item::Struct(s) if is_public(&s.vis) => {
                let name = s.ident.to_string();
                let sig = format_struct_compact(&s);
                decls.push(ExtractedDecl {
                    name,
                    signature: sig,
                });
            }
            Item::Enum(e) if is_public(&e.vis) => {
                let name = e.ident.to_string();
                let variants: Vec<String> =
                    e.variants.iter().map(|v| v.ident.to_string()).collect();
                let sig = format!("pub enum {} {{ {} }}", e.ident, variants.join(", "));
                decls.push(ExtractedDecl {
                    name,
                    signature: sig,
                });
            }
            Item::Fn(f) if is_public(&f.vis) => {
                let name = f.sig.ident.to_string();
                let sig = format!("pub {};", compact_tokens(&f.sig));
                decls.push(ExtractedDecl {
                    name,
                    signature: sig,
                });
            }
            Item::Trait(t) if is_public(&t.vis) => {
                let name = t.ident.to_string();
                let methods: Vec<String> = t
                    .items
                    .iter()
                    .filter_map(|it| match it {
                        TraitItem::Fn(m) => Some(format!("{};", compact_tokens(&m.sig))),
                        _ => None,
                    })
                    .collect();
                let sig = format!("pub trait {} {{ {} }}", t.ident, methods.join(" "));
                decls.push(ExtractedDecl {
                    name,
                    signature: sig,
                });
            }
            Item::Impl(imp) => {
                let self_ty = compact_tokens(&imp.self_ty);
                let pub_methods: Vec<String> = imp
                    .items
                    .iter()
                    .filter_map(|it| match it {
                        ImplItem::Fn(m) if is_public(&m.vis) => {
                            Some(format!("pub {};", compact_tokens(&m.sig)))
                        }
                        _ => None,
                    })
                    .collect();
                if !pub_methods.is_empty() {
                    let sig = format!("impl {self_ty} {{ {} }}", pub_methods.join(" "));
                    decls.push(ExtractedDecl {
                        name: self_ty,
                        signature: sig,
                    });
                }
            }
            _ => {}
        }
    }

    decls
}

fn is_public(vis: &Visibility) -> bool {
    matches!(vis, Visibility::Public(_))
}

fn format_struct_compact(s: &syn::ItemStruct) -> String {
    match &s.fields {
        syn::Fields::Named(named) => {
            let fields: Vec<String> = named
                .named
                .iter()
                .filter_map(|f| {
                    let ident = f.ident.as_ref()?;
                    let vis = if is_public(&f.vis) { "pub " } else { "" };
                    Some(format!("{vis}{ident}: {}", compact_tokens(&f.ty)))
                })
                .collect();
            format!("pub struct {} {{ {} }}", s.ident, fields.join(", "))
        }
        syn::Fields::Unnamed(unnamed) => {
            let fields: Vec<String> = unnamed
                .unnamed
                .iter()
                .map(|f| compact_tokens(&f.ty))
                .collect();
            format!("pub struct {}({});", s.ident, fields.join(", "))
        }
        syn::Fields::Unit => format!("pub struct {};", s.ident),
    }
}

fn compact_tokens<T: ToTokens>(node: &T) -> String {
    node.to_token_stream()
        .to_string()
        .replace(" :: ", "::")
        .replace(" < ", "<")
        .replace(" >", ">")
        .replace(" ,", ",")
        .replace(" ;", ";")
        .replace(" ( ", "(")
        .replace(" )", ")")
        .replace(" & ", "&")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn extracts_compact_signatures_from_sibling_module() {
        let dir = tempdir().expect("tempdir");
        let src_dir = dir.path().join("src");
        std::fs::create_dir_all(&src_dir).expect("mkdir");
        std::fs::write(
            src_dir.join("client.rs"),
            r#"
            /// Huge doc comment that should be stripped.
            pub struct FastClient {
                pub host: String,
                pub port: u16,
            }

            impl FastClient {
                pub fn connect(host: &str, port: u16) -> Result<Self, String> {
                    let mut huge_body = String::new();
                    huge_body.push_str(host);
                    Err(huge_body)
                }

                fn private_helper(&self) {}
            }
            "#,
        )
        .expect("write");

        let mut collector = ProjectContextCollector::new(dir.path(), DEFAULT_MAX_CONTEXT_CHARS);
        let prefix = "use crate::client::FastClient;\n\nfn main() {\n    FastClient::";
        let ctx = collector.collect_for_prefix(prefix);

        assert!(ctx.contains("pub struct FastClient"), "got: {ctx}");
        assert!(ctx.contains("pub fn connect"), "got: {ctx}");
        assert!(!ctx.contains("huge_body"), "bodies must be stripped: {ctx}");
        assert!(
            !ctx.contains("private_helper"),
            "private methods skipped: {ctx}"
        );
    }

    #[test]
    fn respects_max_context_char_budget() {
        let dir = tempdir().expect("tempdir");
        let src_dir = dir.path().join("src");
        std::fs::create_dir_all(&src_dir).expect("mkdir");
        let mut big = String::new();
        for i in 0..50 {
            big.push_str(&format!(
                "pub fn func_{i}(a: usize, b: usize) -> usize {{ a + b }}\n"
            ));
        }
        std::fs::write(src_dir.join("big.rs"), big).expect("write");

        let mut collector = ProjectContextCollector::new(dir.path(), 180);
        let ctx = collector.collect_for_prefix("use crate::big::*;\nfn main() {}");
        assert!(ctx.len() <= 180, "exceeded budget: {} > 180", ctx.len());
        assert!(!ctx.is_empty());
    }
}
