Gem::Specification.new do |spec|
  spec.name          = "tensor"
  spec.version       = "0.1.1"
  spec.summary       = "Fast tensor/matrix operations for Ruby using OpenMP and OpenBLAS"
  spec.description   = "A native Ruby C extension providing parallelized matrix and neural-network style tensor operations."
  spec.authors       = ["Pankaj Doharey"]
  spec.email         = ["pankajdoharey@gmail.com"]

  spec.files         = Dir["lib/**/*", "ruby_matrix.c", "extconf.rb", "AGENTS.md"]
  spec.require_paths = ["lib"]
  spec.extensions    = ["extconf.rb"]

  spec.homepage      = "https://rubygems.org/gems/tensor"
  spec.license       = "MIT"

  # Recommended: set an explicit Ruby version floor; adjust as needed.
  spec.required_ruby_version = ">= 3.0"
end
