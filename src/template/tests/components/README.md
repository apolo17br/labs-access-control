# Componentes do Módulo de Testes

## Header Component

O componente `header.html` é um header reutilizável para todas as páginas do módulo de testes.

### Como usar:

1. **Incluir o componente no template:**
```html
{% include 'tests/components/header.html' %}
```

2. **Definir a página ativa:**
```html
{% set active_page = 'dashboard' %}
{% include 'tests/components/header.html' %}
```

### Páginas disponíveis:
- `dashboard` - Para a página do dashboard
- `sessions` - Para páginas relacionadas a sessões
- `ranking` - Para a página de ranking

### Funcionalidades:
- ✅ Navegação responsiva
- ✅ Dropdown de sessões com carregamento AJAX
- ✅ Design moderno com gradientes
- ✅ Remoção da opção "Auditoria" conforme solicitado
- ✅ Carregamento automático das sessões recentes

### JavaScript incluído:
- Carregamento automático das sessões via AJAX
- Tratamento de erros
- Interface responsiva

### Exemplo de uso completo:
```html
<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Minha Página - Sistema de Reconhecimento Facial</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
</head>
<body>
    <div class="container-fluid">
        <div class="row">
            <div class="col-12">
                {% set active_page = 'dashboard' %}
                {% include 'tests/components/header.html' %}
            </div>
        </div>
        
        <!-- Conteúdo da página -->
        <div class="container mt-4">
            <!-- Seu conteúdo aqui -->
        </div>
    </div>
    
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
```

### Vantagens do componente:
1. **Manutenção centralizada**: Alterações no header são aplicadas em todas as páginas
2. **Consistência visual**: Todas as páginas têm o mesmo design
3. **Funcionalidade unificada**: Dropdown de sessões funciona igual em todas as páginas
4. **Fácil atualização**: Mudanças são propagadas automaticamente
