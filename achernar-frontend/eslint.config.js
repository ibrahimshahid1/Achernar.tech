import js from '@eslint/js'
import globals from 'globals'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import tseslint from 'typescript-eslint'
import { defineConfig, globalIgnores } from 'eslint/config'

export default defineConfig([
  globalIgnores(['dist']),
  {
    files: ['**/*.{ts,tsx}'],
    extends: [
      js.configs.recommended,
      tseslint.configs.recommended,
      reactHooks.configs.flat.recommended,
      reactRefresh.configs.vite,
    ],
    languageOptions: {
      ecmaVersion: 2020,
      globals: globals.browser,
    },
  },
  {
    // The ejected shadcn primitives (redesign plan D2, 7.1) export their cva
    // variant factories and the useSidebar hook next to the components, and
    // other code composes them that way (buttonVariants on a link,
    // toggleVariants inside ToggleGroup). Moving them to separate files would
    // fork the ejected shape, so only these names are allowed: any other
    // non-component export still fails, and every other rule is unchanged.
    // The cost is a full reload instead of Fast Refresh when one of these
    // files is edited.
    files: ['src/components/ui/**/*.tsx'],
    rules: {
      'react-refresh/only-export-components': [
        'error',
        {
          allowConstantExport: true,
          allowCompoundComponents: true,
          allowExportNames: [
            'buttonVariants',
            'buttonGroupVariants',
            'tabsListVariants',
            'toggleVariants',
            'useSidebar',
          ],
        },
      ],
    },
  },
])
