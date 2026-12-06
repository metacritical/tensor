Gem::Specification.new do |spec|
  spec.name          = "tensor"
  spec.version       = "0.3.0"
  spec.summary       = "Fast tensor/matrix operations for Ruby with native CPU and optional Metal and Apple Neural Engine backends"
  spec.description   = "A native Ruby C extension providing parallelized matrix and neural-network style tensor operations."
  spec.authors       = ["Pankaj Doharey"]
  spec.email         = ["pankajdoharey@gmail.com"]

  spec.files         = Dir["CHANGELOG.md", "include/*.h", "lib/**/*", "ruby_matrix.c", "extconf.rb", "README.md", "tensor_ane.{h,m}", "tensor_metal.{h,m}", "LICENSE-Orion"]
  spec.require_paths = ["lib"]
  spec.extensions    = ["extconf.rb"]

  spec.homepage      = "https://selfdotsend.com/tensor/"
  spec.metadata      = {
    "source_code_uri" => "https://github.com/metacritical/tensor",
    "documentation_uri" => "https://selfdotsend.com/tensor/api.html",
    "changelog_uri" => "https://github.com/metacritical/tensor/blob/main/CHANGELOG.md",
    "bug_tracker_uri" => "https://github.com/metacritical/tensor/issues"
  }
  spec.license       = "MIT"

  spec.required_ruby_version = ">= 3.0"
  # Compatibility baseline; tensor/matrix loads this dependency only on request.
  spec.add_dependency "matrix", "~> 0.4.3"
end
